// A group owns one episode. Keep its two retention traces in shared memory.
// Constants mirror the validated version 8 layout in substrate.rs.
RWStructuredBuffer<float> data : register(u0);
cbuffer Shape : register(b0) {
    uint steps, live, inputAt, outputAt;
    uint flags, outputs, populationBase, blockSize;
}
groupshared float chemistry[1024];
groupshared float protein[1024];
groupshared float h[16], prediction[16], x[16], residual[16];
groupshared float scores[256];
groupshared float gain;
groupshared uint selected;
float logistic(float z) {
    float e=exp(-abs(z));
    return z>=0?1.0/(1.0+e):e/(1.0+e);
}
float readout(uint row){
    precise float value=0;
    [unroll] for(uint i=0;i<16;i++) value+=data[row+i]*h[i];
    return value;
}
[numthreads(256,1,1)]
void substrate_main(uint3 tid:SV_GroupThreadID,uint3 block:SV_GroupID){
    uint j=tid.x;
    if(j<16){h[j]=0;prediction[j]=0;}
    for(uint k=j;k<16*live;k+=256){chemistry[k]=0;protein[k]=0;}
    GroupMemoryBarrierWithGroupSync();
    [loop] for(uint t=0;t<steps;t++){
        uint index=block.x*steps+t, at=inputAt+(((flags&8)!=0)?index:17*index), dst=outputAt+outputs*index;
        if(j<16){
            uint tag=(uint)data[at];
            float obs=tag==257?data[at+1+j]:tanh(data[tag*16+j]);
            residual[j]=obs-prediction[j];
            x[j]=tanh(obs+0.25*residual[j]+0.4*h[j]+0.15*obs*h[j]);
        }
        GroupMemoryBarrierWithGroupSync();
        if(j<live){
            precise float score=0;
            [unroll] for(uint i=0;i<16;i++)score+=data[populationBase+j*blockSize+512+i]*x[i];
            scores[j]=score;
        }
        GroupMemoryBarrierWithGroupSync();
        if(j==0){
            uint best=0;
            [loop] for(uint g=1;g<live;g++) if(scores[g]>scores[best]) best=g;
            selected=best;
            gain=logistic(scores[best]);
        }
        GroupMemoryBarrierWithGroupSync();
        float next=0;
        if(j<16){
            uint base=populationBase+selected*blockSize;
            uint key=base+512+j, lane=selected*16+j;
            float c=chemistry[lane],p=protein[lane];
            precise float localValue=0;
            [unroll] for(uint i=0;i<16;i++) localValue+=data[base+16*j+i]*x[i];
            float v=tanh(localValue+readout(base+256+16*j)+data[key+96]*x[j]*c+0.2*p);
            if((flags&1)!=0){
                float a=logistic(data[key+16]+data[key+32]*v+data[key+48]*abs(residual[j]));
                float b=logistic(data[key+64]+data[key+80]*a);
                c+=a*(v-c);p+=b*(c-p);
                chemistry[lane]=c;protein[lane]=p;
            }
            next=tanh(x[j]+gain*(v+0.6*c+0.4*p));
        }
        GroupMemoryBarrierWithGroupSync();
        if(j<16) h[j]=next;
        GroupMemoryBarrierWithGroupSync();
        if(j<16 && (flags&2)!=0) prediction[j]=tanh(readout(8720+16*j));
        if((flags&4)!=0){
            if(j<16) data[dst+j]=h[j];
        }else if(outputs==16){
            if(j<16) data[dst+j]=tanh(readout(8464+16*j));
        }else{
            float y=data[8208+j]+readout(4112+16*j);
            scores[j]=y;
            GroupMemoryBarrierWithGroupSync();
            [unroll] for(uint r=128;r>0;r>>=1){
                if(j<r)scores[j]=max(scores[j],scores[j+r]);
                GroupMemoryBarrierWithGroupSync();
            }
            y=exp(y-scores[0]);
            GroupMemoryBarrierWithGroupSync();
            scores[j]=y;
            GroupMemoryBarrierWithGroupSync();
            [unroll] for(uint s=128;s>0;s>>=1){
                if(j<s)scores[j]+=scores[j+s];
                GroupMemoryBarrierWithGroupSync();
            }
            data[dst+j]=y/scores[0];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}


// Frozen recurrence: each thread owns one output row and its bias. The first
// dispatch writes resident representations; this one reads them and updates
// the shared output adapter. No probabilities or traces cross the PCIe bus.
[numthreads(256,1,1)]
void substrate_readout_train(uint3 tid:SV_GroupThreadID){
    uint j=tid.x;
    uint row=4112+16*j;
    float grad[16];
    [unroll] for(uint k=0;k<16;k++)grad[k]=0;
    float db=0;
    [loop] for(uint t=0;t<steps;t++){
        precise float logit=0;
        [unroll] for(uint i=0;i<16;i++)logit+=data[row+i]*data[outputAt+16*t+i];
        logit+=data[8208+j];
        scores[j]=logit;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint m=128;m>0;m>>=1){
            if(j<m)scores[j]=max(scores[j],scores[j+m]);
            GroupMemoryBarrierWithGroupSync();
        }
        float p=exp(logit-scores[0]);
        GroupMemoryBarrierWithGroupSync();
        scores[j]=p;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint n=128;n>0;n>>=1){
            if(j<n)scores[j]+=scores[j+n];
            GroupMemoryBarrierWithGroupSync();
        }
        float d=p/scores[0]-(j==(uint)data[inputAt+t]?1.0:0.0);
        db+=d;
        [unroll] for(uint k=0;k<16;k++)grad[k]+=d*data[outputAt+16*t+k];
        GroupMemoryBarrierWithGroupSync();
    }
    float norm=db*db;
    [unroll] for(uint k=0;k<16;k++)norm+=grad[k]*grad[k];
    scores[j]=norm;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint n=128;n>0;n>>=1){
        if(j<n)scores[j]+=scores[j+n];
        GroupMemoryBarrierWithGroupSync();
    }
    float eta=asfloat(flags)/max((float)steps,sqrt(scores[0]));
    [unroll] for(uint k=0;k<16;k++)data[row+k]=clamp(data[row+k]-eta*grad[k],-8.0,8.0);
    data[8208+j]=clamp(data[8208+j]-eta*db,-8.0,8.0);
}


// A tile of 16 observations per group keeps many Pascal SMs busy. The
// second pass sums tile gradients, clips their global norm, then updates.
[numthreads(256,1,1)]
void substrate_readout_partial(uint3 tid:SV_GroupThreadID,uint3 block:SV_GroupID){
    uint j=tid.x,row=4112+16*j;
    float grad[16];
    [unroll] for(uint k=0;k<16;k++)grad[k]=0;
    float db=0;
    [loop] for(uint t=16*block.x;t<min(steps,16*(block.x+1));t++){
        precise float logit=0;
        [unroll] for(uint i=0;i<16;i++)logit+=data[row+i]*data[outputAt+16*t+i];
        logit+=data[8208+j];
        scores[j]=logit;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint m=128;m>0;m>>=1){
            if(j<m)scores[j]=max(scores[j],scores[j+m]);
            GroupMemoryBarrierWithGroupSync();
        }
        float p=exp(logit-scores[0]);
        GroupMemoryBarrierWithGroupSync();
        scores[j]=p;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint n=128;n>0;n>>=1){
            if(j<n)scores[j]+=scores[j+n];
            GroupMemoryBarrierWithGroupSync();
        }
        float d=p/scores[0]-(j==(uint)data[inputAt+t]?1.0:0.0);
        db+=d;
        [unroll] for(uint k=0;k<16;k++)grad[k]+=d*data[outputAt+16*t+k];
        GroupMemoryBarrierWithGroupSync();
    }
    uint dest=populationBase+4352*block.x+17*j;
    [unroll] for(uint k=0;k<16;k++)data[dest+k]=grad[k];
    data[dest+16]=db;
}
[numthreads(256,1,1)]
void substrate_readout_reduce(uint3 tid:SV_GroupThreadID){
    uint j=tid.x,row=4112+16*j;
    float grad[17];
    [unroll] for(uint k=0;k<17;k++)grad[k]=0;
    [loop] for(uint t=0;t<live;t++){
        uint at=populationBase+4352*t+17*j;
        [unroll] for(uint k=0;k<17;k++)grad[k]+=data[at+k];
    }
    float norm=0;
    [unroll] for(uint k=0;k<17;k++)norm+=grad[k]*grad[k];
    scores[j]=norm;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint n=128;n>0;n>>=1){
        if(j<n)scores[j]+=scores[j+n];
        GroupMemoryBarrierWithGroupSync();
    }
    float eta=asfloat(flags)/max((float)steps,sqrt(scores[0]));
    [unroll] for(uint k=0;k<16;k++)data[row+k]=clamp(data[row+k]-eta*grad[k],-8.0,8.0);
    data[8208+j]=clamp(data[8208+j]-eta*grad[16],-8.0,8.0);
}
