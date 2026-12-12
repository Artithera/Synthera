// One thread group per independent stream. All lanes execute the same
// number of steps, including padding in the last partial window.
RWStructuredBuffer<float> mem : register(u0);
cbuffer Layout : register(b0) {
    uint width, groups, banks, steps;
    uint stateBase, inputBase, outputBase, credit;
};
groupshared float scores[256];
groupshared float features[256];
groupshared uint winner;
groupshared float gain;
groupshared float normalizer;
groupshared float peak;
float logistic(float x) {
    float e=exp(-abs(x));
    return x>=0 ? 1.0/(1.0+e) : e/(1.0+e);
}
// Reproduce the wrapping 64 bit host hash with 16 bit partial products.
uint bucket(uint key) {
    uint u=key&65535, t=key>>16;
    uint a=u*0x7c15u;
    uint b=u*0x7f4au + t*0x7c15u + (a>>16);
    uint hi=key*0x9e3779b9u + t*0x7f4au + (b>>16);
    uint lo=key*0x7f4a7c15u;
    return ((hi%banks)*((0xffffffffu%banks+1)%banks)+((lo^hi)%banks))%banks;
}
[numthreads(256,1,1)]
void forward_main(uint3 lane:SV_GroupThreadID,uint3 streamId:SV_GroupID) {
    uint j=lane.x, stream=streamId.x, units=groups*width;
    uint state=stateBase+stream*(3+width+3*units);
    uint bus=state+3, volt=bus+width;
    uint previous=(uint)mem[state], symbol=(uint)mem[state+1];
    float surprise=mem[state+2];
    [loop] for(uint step=0;step<steps;step++) {
        uint pos=stream*credit+step;
        uint target=(uint)mem[inputBase+pos];
        uint outAt=outputBase+pos*(258+11*width);
        uint bank=bucket(previous*257+symbol);
        uint first=bank*groups/banks, end=(bank+1)*groups/banks;
        uint g=first+j;
        uint router=256+symbol*groups;
        if(g<end) {
            precise float energy=0;
            [loop] for(uint k=0;k<width;k++) energy+=abs(mem[volt+g*width+k]);
            scores[j]=mem[router+g]+0.08*energy/width;
        }
        GroupMemoryBarrierWithGroupSync();
        if(j==0) {
            uint best=0;
            [loop] for(uint b=1;b<end-first;b++) if(scores[b]>scores[best]) best=b;
            winner=first+best;
            gain=2.0*logistic(mem[router+winner]);
            mem[outAt]=winner;
            mem[outAt+1]=gain;
        }
        GroupMemoryBarrierWithGroupSync();
        uint weights=256+257*groups+winner*521*width;
        uint head=weights+257*width, params=head+256*width;
        uint loc=volt+winner*width+j, dest=outAt+258+j;
        float v=0,c=0,p=0,neighbor=0;
        if(j<width) {
            v=mem[loc]; c=mem[loc+units]; p=mem[loc+2*units];
            neighbor=mem[volt+winner*width+(j+width-1)%width];
        }
        DeviceMemoryBarrierWithGroupSync();
        if(j<width) {
            float prior=mem[bus+j];
            precise float drive=mem[weights+symbol*width+j]+mem[params+j]*v+
                mem[params+width+j]*c+mem[params+2*width+j]*p+
                mem[params+3*width+j]*neighbor+mem[params+4*width+j]*prior;
            float act=tanh(drive), gate=logistic(mem[params+5*width+j]+0.12*p+0.20*surprise);
            float rc=logistic(mem[params+6*width+j]),rp=logistic(mem[params+7*width+j]);
            precise float next=v+gate*(act-v);
            precise float chem=rc*c+(1.0-rc)*next;
            features[j]=tanh(16.0*next);
            mem[loc]=next; mem[loc+units]=chem; mem[loc+2*units]=rp*p+(1.0-rp)*chem;
            mem[bus+j]=next;
            mem[dest]=prior; mem[dest+width]=v; mem[dest+2*width]=c; mem[dest+3*width]=p;
            mem[dest+4*width]=next; mem[dest+5*width]=features[j]; mem[dest+6*width]=chem;
            mem[dest+7*width]=act; mem[dest+8*width]=gate; mem[dest+9*width]=rc;
            mem[dest+10*width]=rp;
        }
        GroupMemoryBarrierWithGroupSync();
        precise float dotProduct=0;
        [loop] for(uint h=0;h<width;h++) dotProduct+=mem[head+j*width+h]*features[h];
        scores[j]=mem[j]+gain*rsqrt((float)width)*dotProduct;
        GroupMemoryBarrierWithGroupSync();
        if(j==0){
            float largest=scores[0];
            [loop] for(uint r=1;r<256;r++) largest=max(largest,scores[r]);
            peak=largest;
        }
        GroupMemoryBarrierWithGroupSync();
        scores[j]=exp(scores[j]-peak);
        GroupMemoryBarrierWithGroupSync();
        if(j==0) {
            precise float total=0;
            [loop] for(uint r=0;r<256;r++) total+=scores[r];
            normalizer=total;
        }
        GroupMemoryBarrierWithGroupSync();
        mem[outAt+2+j]=scores[j]/normalizer;
        float nll=-log(max(scores[target]/normalizer,1e-30));
        surprise=0.95*surprise+0.05*min(3.0,nll/5.54518);
        previous=symbol; symbol=target;
        AllMemoryBarrierWithGroupSync();
    }
    if(j==0){mem[state]=previous;mem[state+1]=symbol;mem[state+2]=surprise;}
}
