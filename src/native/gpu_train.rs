//! Direct3D 11 compute for batched byte head gradients and state adjoints.
//! The hardware device, shader and buffers remain resident across windows.
//! COM slots and C layouts are from d3d11.h and d3dcompiler.h.
use crate::Result;
use std::{ffi::c_void, ptr::{null, null_mut}};

type Raw = *mut c_void;
type Status = i32;
#[repr(C)]
struct Buffer { bytes: u32, usage: u32, bind: u32, cpu: u32, misc: u32, stride: u32 }
#[repr(C)]
struct Data { data: Raw, row: u32, depth: u32 }
#[repr(C)]
struct Region { left: u32, top: u32, front: u32, right: u32, bottom: u32, back: u32 }

#[link(name = "d3d11")]
extern "system" {
    fn D3D11CreateDevice(adapter: Raw, driver: u32, software: Raw, flags: u32,
        levels: *const u32, count: u32, sdk: u32, device: *mut Raw,
        level: *mut u32, context: *mut Raw) -> Status;
}
#[link(name = "d3dcompiler")]
extern "system" {
    fn D3DCompile(source: *const u8, size: usize, name: *const u8, defines: Raw,
        include: Raw, entry: *const u8, target: *const u8, flags: u32, flags2: u32,
        code: *mut Raw, errors: *mut Raw) -> Status;
}

#[derive(Default)]
struct Com(Raw);
macro_rules! method {
    ($obj:expr, $slot:literal, ($($arg:ty),*) -> $ret:ty) => {{
        let table = *($obj.0 as *const *const Raw);
        std::mem::transmute::<Raw, unsafe extern "system" fn(Raw,$($arg),*) -> $ret>(*table.add($slot))
    }};
}
impl Drop for Com {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { method!(self,2,()->u32)(self.0); } }
    }
}
fn check(code: Status, op: &str) -> Result<()> {
    if code < 0 { Err(format!("{op} failed ({code:#x})").into()) } else { Ok(()) }
}

// Tiled head gradient D^T*X and state gradient D*W. Each 8x8
// thread group loads one tile from each input. Each thread owns one output
// and accumulates in the same reverse temporal / ascending byte order.
const HLSL: &[u8] = br"
RWStructuredBuffer<float> v : register(u0);
RWStructuredBuffer<float> resident : register(u1);
cbuffer DispatchBounds : register(b0) {
    uint max_records;
    uint group_offset;
    uint resident_mode;
    uint padding;
    float eta;
    float beta;
    uint2 padding2;
};
groupshared float lhs[8][8];
groupshared float rhs[8][8];
groupshared float scaled_lhs[8][8];
groupshared float gain_terms[8][8];
groupshared uint packed_terms[8][8];

// For even widths adjacent columns share a tile. Keep the rounded FP32
// replica for resident replay while emitting both halves in a single write.
void store_head(uint w,uint head,uint z,uint j,uint row,float sum) {
    uint i=row*w+j;
    if(padding==0) {
        if(j<w) v[head+i]=sum;
    } else {
        uint x=j%8,y=row%8;
        uint bits=f32tof16(sum*32.0)&65535;
        packed_terms[y][x]=bits;
        GroupMemoryBarrierWithGroupSync();
        if(j<w) {
            v[head+i]=f16tof32(bits)/32.0;
            uint dst=padding+(head-padding2.x)-z*(128*w);
            if(x%2==0) v[dst+i/2]=asfloat(bits|(packed_terms[y][x+1]<<16));
        }
    }
}

// The loop bound is dispatch-uniform constant-buffer data, not UAV data.
// Per-group record counts guard only loads, arithmetic and stores, never
// barriers. Padded lanes participate in every synchronization.
[numthreads(8,8,1)]
void head_main(uint3 id:SV_DispatchThreadID,uint3 local:SV_GroupThreadID,uint3 group:SV_GroupID) {
    uint w=(uint)v[0], h=1+5*(group.z+group_offset), n=(uint)v[h];
    uint records=(uint)v[h+2], outhead=(uint)v[h+3];
    uint stride=2+w+256, j=id.x, row=id.y, x=local.x, y=local.y;
    precise float sum=0;
    [loop] for(uint base=0;base<max_records;base+=8) {
        uint t=base+x, r=records+t*stride;
        float d=0;
        if(t<n && row<256) d=v[r+2+w+row]*v[r]*v[r+1];
        lhs[y][x]=d;
        rhs[y][x]=0;
        if(base+y<n && j<w) rhs[y][x]=v[records+(base+y)*stride+2+j];
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint k=0;k<8;k++) {
            if(base+k<n) sum+=lhs[y][k]*rhs[k][x];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    store_head(w,outhead,group.z+group_offset,j,row,sum);
}

// Groups with very few records benefit from a direct dot product;
// avoid tiled synchronization entirely for these short reductions.
[numthreads(8,8,1)]
void small_head_main(uint3 id:SV_DispatchThreadID,uint3 group:SV_GroupID) {
    uint w=(uint)v[0], h=1+5*(group.z+group_offset), n=(uint)v[h];
    uint records=(uint)v[h+2], outhead=(uint)v[h+3];
    uint stride=2+w+256, j=id.x, row=id.y;
    precise float sum=0;
    [loop] for(uint t=0;t<n && j<w;t++) {
        uint r=records+t*stride;
        sum+=(v[r+2+w+row]*v[r]*v[r+1])*v[r+2+j];
    }
    store_head(w,outhead,group.z+group_offset,j,row,sum);
}

[numthreads(8,8,1)]
void state_main(uint3 id:SV_DispatchThreadID,uint3 local:SV_GroupThreadID,uint3 group:SV_GroupID) {
    uint w=(uint)v[0], h=1+5*(group.z+group_offset), n=(uint)v[h];
    uint weights=(uint)v[h+1], records=(uint)v[h+2], outstate=(uint)v[h+4];
    uint stride=2+w+256, j=id.x, row=id.y, x=local.x, y=local.y;
    uint r=records+row*stride;
    precise float sum=0, scaled=0;
    [loop] for(uint base=0;base<256;base+=8) {
        float d=0, ds=0;
        if(row<n) {
            d=v[r+2+w+base+x];
            ds=d*v[r]*v[r+1];
        }
        lhs[y][x]=d;
        scaled_lhs[y][x]=ds;
        rhs[y][x]=0;
        if(j<w) {
            uint at=weights+(base+y)*w+j;
            if(resident_mode!=0) rhs[y][x]=resident[at];
            else rhs[y][x]=v[at];
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint k=0;k<8;k++) {
            sum+=lhs[y][k]*rhs[k][x];
            scaled+=scaled_lhs[y][k]*rhs[k][x];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(padding!=0) outstate=padding+(outstate-padding2.x)-(group.z+group_offset+1)*(128*w);
    uint tiles=(w+7)/8, outbase=outstate+row*(w+tiles);
    // Reduce the gain derivative on-device, retaining one partial per
    // eight lanes. Padded threads reach the barrier too.
    float term=0;
    if(row<n && j<w) {
        v[outbase+j]=scaled;
        term=sum*v[r+2+j]*v[r+1];
    }
    gain_terms[y][x]=term;
    GroupMemoryBarrierWithGroupSync();
    if(row<n && x==0) {
        precise float gain=0;
        [unroll] for(uint k=0;k<8;k++) gain+=gain_terms[y][k];
        v[outbase+w+group.x]=gain;
    }
}

// Pack pairs of head gradients as scaled binary16. State adjoints remain
// FP32. Round the original device gradient too, for consistent replay.
[numthreads(64,1,1)]
void pack_gradients(uint3 id:SV_DispatchThreadID,uint3 group:SV_GroupID) {
    uint w=(uint)v[0], h=1+5*group.z, n=(uint)v[h];
    uint size=256*w, head=(uint)v[h+3], state=(uint)v[h+4];
    uint count=n*(w+(w+7)/8), i=id.x;
    uint dst=padding+(head-padding2.x)-group.z*(size/2);
    if(i<size/2) {
        float a=v[head+2*i], b=v[head+2*i+1];
        uint x=f32tof16(a*32.0)&65535, y=f32tof16(b*32.0)&65535;
        v[dst+i]=asfloat(x|(y<<16));
        v[head+2*i]=f16tof32(x)/32.0;
        v[head+2*i+1]=f16tof32(y)/32.0;
    } else if(i<size/2+count) {
        v[dst+i]=v[state+i-size/2];
    }
}

// Replay the CPU's clipped sparse momentum update using device-resident gradients.
[numthreads(64,1,1)]
void resident_step(uint3 id:SV_DispatchThreadID,uint3 group:SV_GroupID) {
    uint w=(uint)v[0], h=1+5*group.z, size=256*w;
    uint i=id.x;
    if(i>=size) return;
    uint offset=(uint)v[h+1]+i, grad=(uint)v[h+3]+i;
    precise float velocity=beta*resident[offset+size]+eta*v[grad];
    precise float weight=resident[offset]-velocity;
    resident[offset+size]=velocity;
    resident[offset]=weight;
}";

#[path="gpu_forward.rs"]
mod forward;
pub(crate) use forward::Forward;
#[path="gpu_substrate.rs"]
mod substrate;
pub use substrate::{DeviceNetwork,DeviceReadout};

fn compile(entry: &std::ffi::CStr) -> Result<Com> {
    let source=if entry==c"forward_main"{&include_bytes!("forward.hlsl")[..]}
        else if entry==c"substrate_main"||entry==c"substrate_readout_train"||entry==c"substrate_readout_partial"||entry==c"substrate_readout_reduce"{&include_bytes!("substrate.hlsl")[..]}else{HLSL};
    let (mut blob, mut errors) = (Com::default(), Com::default());
    unsafe {
        let status = D3DCompile(source.as_ptr(), source.len(), null(), null_mut(), null_mut(),
            entry.as_ptr().cast(), c"cs_5_0".as_ptr().cast(), 0, 0, &mut blob.0, &mut errors.0);
        if status < 0 && !errors.0.is_null() {
            let bytes = std::slice::from_raw_parts(method!(errors,3,()->Raw)(errors.0).cast::<u8>(),
                method!(errors,4,()->usize)(errors.0));
            return Err(format!("GPU training shader {}: {}", entry.to_string_lossy(),
                String::from_utf8_lossy(bytes)).into());
        }
        check(status, "GPU training shader compile")?;
    }
    Ok(blob)
}

fn create_shader(device: &Com, entry: &std::ffi::CStr) -> Result<Com> {
    let blob = compile(entry)?;
    let mut shader = Com::default();
    unsafe {
        let addr = method!(blob,3,()->Raw)(blob.0);
        let len = method!(blob,4,()->usize)(blob.0);
        check(method!(device,18,(Raw,usize,Raw,*mut Raw)->Status)(
            device.0, addr, len, null_mut(), &mut shader.0), "GPU training compute shader")?;
    }
    Ok(shader)
}

#[cfg(test)]
#[test]
fn tiled_shaders_compile_without_gpu() -> Result<()> {
    compile(c"forward_main")?;
    compile(c"substrate_main")?;
    compile(c"substrate_readout_train")?;
    compile(c"substrate_readout_partial")?;
    compile(c"substrate_readout_reduce")?;
    compile(c"head_main")?;
    compile(c"small_head_main")?;
    compile(c"state_main")?;
    compile(c"resident_step")?;
    compile(c"pack_gradients")?;
    Ok(())
}

struct ResidentHeads {
    storage:Com,
    view:Com,
    shader:Com,
    head_size:usize,
    slots:Vec<Option<usize>>,
    valid:Vec<bool>,
    last_use:Vec<u64>,
    clock:u64,
    scratch:Vec<f32>,
}
pub(crate) struct Kernel {
    device: Com,
    context: Com,
    head_shader: Com,
    small_head_shader: Com,
    state_shader: Com,
    pack_shader:Option<Com>,
    packed_layout:Vec<(usize,usize)>,
    pending_full:usize,
    bounds: Com,
    storage: Com,
    staging: Com,
    view: Com,
    capacity: usize,
    pending: usize,
    peak_local: Option<u64>,
    upload_bytes: u64,
    readback_bytes: u64,
    dispatches: u64,
    resident:Option<ResidentHeads>,
    last_groups:usize,
    cache_hits:u64,
    cache_misses:u64,
    resident_steps:u64,
}
impl Kernel {
    pub fn new() -> Result<Self> {
        let (mut device, mut context, mut bounds) =
            (Com::default(), Com::default(), Com::default());
        // Hardware driver only. WARP software execution is not selected.
        unsafe {
            check(D3D11CreateDevice(null_mut(), 1, null_mut(), 0, &0xb000, 1, 7,
                &mut device.0, null_mut(), &mut context.0), "D3D11 hardware device")?;
            let desc = Buffer { bytes: 32, usage: 0, bind: 4, cpu: 0, misc: 0, stride: 0 };
            check(method!(device,3,(*const Buffer,*const Data,*mut Raw)->Status)(
                device.0, &desc, null(), &mut bounds.0), "GPU training dispatch constants")?;
        }
        let head_shader = create_shader(&device, c"head_main")?;
        let small_head_shader = create_shader(&device, c"small_head_main")?;
        let state_shader = create_shader(&device, c"state_main")?;
        Ok(Self { device, context, head_shader, small_head_shader, state_shader, pack_shader:None,packed_layout:Vec::new(),pending_full:0,bounds, storage: Com::default(), staging: Com::default(),
            view: Com::default(), capacity: 0, pending: 0, peak_local: None,
            upload_bytes: 0, readback_bytes: 0, dispatches: 0, resident:None,
            last_groups:0,cache_hits:0,cache_misses:0,resident_steps:0 })
    }

    pub fn enable_resident(&mut self, groups:usize, width:usize)->Result<()> {
        if groups==0 || width==0 || width>512 || self.pending!=0 {
            return Err("invalid resident GPU head configuration".into());
        }
        let head_size=256*width;
        // Up to 128 MiB with velocity mirrors. Residency can exceed a
        // dispatch's 256 groups. Slot offsets are multiples of 512 floats.
        let slots=groups.min(1024).min((32*1024*1024)/(2*head_size));
        let mut storage=Com::default();
        let mut view=Com::default();
        let desc=Buffer{bytes:(slots*2*head_size*4) as u32,usage:0,bind:128,cpu:0,misc:64,stride:4};
        unsafe {
            check(method!(self.device,3,(*const Buffer,*const Data,*mut Raw)->Status)(
                self.device.0,&desc,null(),&mut storage.0),"GPU resident head buffer")?;
            check(method!(self.device,8,(Raw,Raw,*mut Raw)->Status)(
                self.device.0,storage.0,null_mut(),&mut view.0),"GPU resident head view")?;
        }
        let shader=create_shader(&self.device,c"resident_step")?;
        self.resident=Some(ResidentHeads{storage,view,shader,head_size,slots:vec![None;slots],
            valid:vec![false;slots],last_use:vec![0;slots],clock:0,scratch:vec![0.;2*head_size]});
        self.sample_local();
        Ok(())
    }
    pub fn resident_enabled(&self)->bool {self.resident.is_some()}
    pub fn enable_packed(&mut self)->Result<()> {
        if self.resident.is_none()||self.pending!=0{return Err("packed gradients require resident heads".into());}
        self.pack_shader=Some(create_shader(&self.device,c"pack_gradients")?);Ok(())
    }
    pub fn packed_enabled(&self)->bool {self.pack_shader.is_some()}
    pub fn invalidate_resident(&mut self) {
        if let Some(cache)=&mut self.resident {cache.valid.fill(false);}
    }
    pub fn invalidate_cpu_groups(&mut self,touched:&[usize],selected:&[usize]) {
        if let Some(cache)=&mut self.resident {
            for (slot,group) in cache.slots.iter().enumerate(){
                if group.is_some_and(|g|touched.binary_search(&g).is_ok()&&selected.binary_search(&g).is_err()) {cache.valid[slot]=false;}
            }
        }
    }

    pub fn prepare_head(&mut self, group:usize, touched:&[usize], weights:&[f32],
                        velocity:Option<&[f32]>)->Result<usize> {
        let cache=self.resident.as_mut().ok_or("resident cache not enabled")?;
        if touched.len()>cache.slots.len() || weights.len()!=cache.head_size ||
            velocity.is_some_and(|v|v.len()!=cache.head_size) {
            return Err("resident head cache cannot fit this active batch".into());
        }
        let slot=if let Some(i)=cache.slots.iter().position(|&g|g==Some(group)){i}
        else {
            let i=cache.slots.iter().enumerate()
                .filter(|(_,g)|g.is_none_or(|g|touched.binary_search(&g).is_err()))
                .min_by_key(|(i,g)|(g.is_some(),cache.last_use[*i]))
                .map(|(i,_)|i).ok_or("resident head cache has no evictable slot")?;
            cache.slots[i]=Some(group);cache.valid[i]=false;i
        };
        cache.clock+=1;
        cache.last_use[slot]=cache.clock;
        let offset=slot*2*cache.head_size;
        if cache.valid[slot] {self.cache_hits+=1;return Ok(offset);}
        cache.scratch[..cache.head_size].copy_from_slice(weights);
        if let Some(v)=velocity {cache.scratch[cache.head_size..].copy_from_slice(v);}
        else {cache.scratch[cache.head_size..].fill(0.);}
        let bytes=cache.scratch.len()*4;
        let region=Region{left:(offset*4) as u32,top:0,front:0,right:(offset*4+bytes) as u32,bottom:1,back:1};
        unsafe {
            method!(self.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                self.context.0,cache.storage.0,0,&region,cache.scratch.as_ptr().cast(),0,0);
        }
        self.upload_bytes+=bytes as u64;
        self.cache_misses+=1;
        cache.valid[slot]=true;
        Ok(offset)
    }

    pub fn replay_resident(&mut self, width:usize,eta:f32,beta:f32)->Result<()> {
        let Some(cache)=&self.resident else{return Ok(());};
        if self.pending!=0 || self.last_groups==0 || 256*width!=cache.head_size {
            return Err("invalid resident optimizer replay".into());
        }
        let constants=[0,0,1,0,eta.to_bits(),beta.to_bits(),0,0];
        unsafe {
            let views=[self.view.0,cache.view.0];
            method!(self.context,68,(u32,u32,*const Raw,*const u32)->())(
                self.context.0,0,2,views.as_ptr(),null());
            method!(self.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                self.context.0,self.bounds.0,0,null(),constants.as_ptr().cast(),0,0);
            method!(self.context,71,(u32,u32,*const Raw)->())(self.context.0,0,1,&self.bounds.0);
            method!(self.context,69,(Raw,Raw,u32)->())(self.context.0,cache.shader.0,null_mut(),0);
            method!(self.context,41,(u32,u32,u32)->())(
                self.context.0,(cache.head_size.div_ceil(64)) as u32,1,self.last_groups as u32);
            let empty=[null_mut(),null_mut()];
            method!(self.context,68,(u32,u32,*const Raw,*const u32)->())(
                self.context.0,0,2,empty.as_ptr(),null());
        }
        self.upload_bytes+=32;
        self.dispatches+=1;
        self.resident_steps+=1;
        // Periodically resynchronize possible FP32 rounding differences.
        if self.resident_steps%32==0 {self.invalidate_resident();}
        Ok(())
    }

    fn reserve(&mut self, items: usize) -> Result<()> {
        if items <= self.capacity { return Ok(()); }
        let capacity = items.next_power_of_two();
        if capacity > 8*1024*1024 { return Err("GPU training staging limit exceeded".into()); }
        let bytes = (capacity * 4) as u32;
        let storage = Buffer { bytes, usage: 0, bind: 128, cpu: 0, misc: 64, stride: 4 };
        let staging = Buffer { bytes, usage: 3, bind: 0, cpu: 0x20000, misc: 0, stride: 0 };
        let (mut a, mut b, mut view) = (Com::default(), Com::default(), Com::default());
        unsafe {
            let create = method!(self.device,3,(*const Buffer,*const Data,*mut Raw)->Status);
            check(create(self.device.0, &storage, null(), &mut a.0), "GPU training buffer")?;
            check(create(self.device.0, &staging, null(), &mut b.0), "GPU training readback buffer")?;
            check(method!(self.device,8,(Raw,Raw,*mut Raw)->Status)(
                self.device.0, a.0, null_mut(), &mut view.0), "GPU training view")?;
        }
        self.view = view; self.storage = a; self.staging = b; self.capacity = capacity;
        self.sample_local();
        Ok(())
    }

    pub fn submit(&mut self, data: &[f32], groups: usize, records: usize, width: usize, inputs: usize) -> Result<()> {
        if self.pending != 0 || inputs == 0 || inputs >= data.len() || groups == 0 || groups > 256 ||
            records == 0 || records > 512 || width == 0 || width > 512 {
            return Err("invalid GPU training dispatch".into());
        }
        // Packing orders metadata by record count. Bucket short groups
        // separately so a single long group does not pad every reduction.
        let counts: Vec<usize> = (0..groups).map(|g| data[1+5*g] as usize).collect();
        let buckets = dispatch_buckets(&counts);
        if counts.last().copied()!=Some(records) || counts.windows(2).any(|w|w[0]>w[1])
            || counts.iter().any(|&n|n==0 || n>512) {
            return Err("invalid GPU group record order".into());
        }
        let full=data.len()-inputs;
        let size=256*width;
        self.packed_layout.clear();
        let packed=if self.packed_enabled(){
            for &n in &counts {self.packed_layout.push((size,n*(width+width.div_ceil(8))));}
            full-groups*size/2
        }else{full};
        let output_start=if self.packed_enabled(){data.len()}else{inputs};
        let fused=self.packed_enabled() && width%2==0;
        let pack_pass=self.packed_enabled() && !fused;
        self.reserve(output_start+packed)?;
        // SAFETY: buffer region is in bytes and within capacity; the dispatch
        // bounds are checked above. Mapped contents are copied before Unmap.
        unsafe {
            let region = Region { left: 0, top: 0, front: 0, right: (inputs*4) as u32, bottom: 1, back: 1 };
            method!(self.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                self.context.0, self.storage.0, 0, &region, data.as_ptr().cast(), 0, 0);
            let views=[self.view.0,self.resident.as_ref().map_or(null_mut(),|c|c.view.0)];
            method!(self.context,68,(u32,u32,*const Raw,*const u32)->())(
                self.context.0, 0, 2, views.as_ptr(), null());
            method!(self.context,71,(u32,u32,*const Raw)->())(
                self.context.0, 0, 1, &self.bounds.0);
            let set_shader = method!(self.context,69,(Raw,Raw,u32)->());
            let dispatch = method!(self.context,41,(u32,u32,u32)->());
            for &(first,count,max_records) in &buckets {
                let constants = [max_records as u32, first as u32, u32::from(self.resident.is_some()),
                    if fused {data.len() as u32}else{0},0,0,inputs as u32,0];
                method!(self.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                    self.context.0, self.bounds.0, 0, null(), constants.as_ptr().cast(), 0, 0);
                let shader = if max_records<=8 {&self.small_head_shader} else {&self.head_shader};
                set_shader(self.context.0, shader.0, null_mut(), 0);
                dispatch(self.context.0, width.div_ceil(8) as u32, 32, count as u32);
                set_shader(self.context.0, self.state_shader.0, null_mut(), 0);
                dispatch(self.context.0, width.div_ceil(8) as u32, max_records.div_ceil(8) as u32, count as u32);
            }
            if let Some(shader)=self.pack_shader.as_ref().filter(|_|pack_pass) {
                let constants=[0,0,1,data.len() as u32,0,0,inputs as u32,0];
                method!(self.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                    self.context.0,self.bounds.0,0,null(),constants.as_ptr().cast(),0,0);
                set_shader(self.context.0,shader.0,null_mut(),0);
                dispatch(self.context.0,(size/2+records*(width+width.div_ceil(8))).div_ceil(64) as u32,1,groups as u32);
            }
            let empty=[null_mut(),null_mut()];
            method!(self.context,68,(u32,u32,*const Raw,*const u32)->())(
                self.context.0, 0, 2, empty.as_ptr(), null());
            let output = Region { left: (output_start*4) as u32, top: 0, front: 0,
                right: ((output_start+packed)*4) as u32, bottom: 1, back: 1 };
            // Copy only the output range to staging offset zero.
            method!(self.context,46,(Raw,u32,u32,u32,u32,Raw,u32,*const Region)->())(
                self.context.0, self.staging.0, 0, 0, 0, 0, self.storage.0, 0, &output);
        }
        self.pending=packed;
        self.pending_full=full;
        self.last_groups=groups;
        self.upload_bytes += (inputs*4 + (buckets.len()+usize::from(pack_pass))*32) as u64;
        self.readback_bytes += (self.pending*4) as u64;
        self.dispatches += (2*buckets.len()+usize::from(pack_pass)) as u64;
        Ok(())
    }

    pub fn finish(&mut self, output: &mut [f32]) -> Result<()> {
        if self.pending == 0 || output.len() != self.pending_full {
            return Err("invalid pending GPU training readback".into());
        }
        let pending=self.pending;
        self.pending = 0;
        self.pending_full=0;
        unsafe {
            let mut mapped = Data { data: null_mut(), row: 0, depth: 0 };
            check(method!(self.context,14,(Raw,u32,u32,u32,*mut Data)->Status)(
                self.context.0, self.staging.0, 0, 1, 0, &mut mapped), "GPU training map")?;
            let mapped_values=std::slice::from_raw_parts(mapped.data.cast::<f32>(),pending);
            if self.packed_layout.is_empty(){output.copy_from_slice(mapped_values);}
            else {
                let(mut src,mut dst)=(0,0);
                for &(head,state) in &self.packed_layout {
                    for i in 0..head/2 {
                        let bits=mapped_values[src+i].to_bits();
                        output[dst+2*i]=half(bits as u16)/32.;
                        output[dst+2*i+1]=half((bits>>16) as u16)/32.;
                    }
                    src+=head/2;dst+=head;
                    output[dst..dst+state].copy_from_slice(&mapped_values[src..src+state]);
                    src+=state;dst+=state;
                }
                debug_assert_eq!(src,pending);debug_assert_eq!(dst,output.len());
            }
            method!(self.context,15,(Raw,u32)->())(self.context.0, self.staging.0, 0);
        }
        Ok(())
    }

    // Sample at buffer growth and at shutdown, not every optimizer window.
    fn sample_local(&mut self) {
        self.peak_local = self.peak_local.max(unsafe { local_bytes(&self.device) });
    }
}
impl Drop for Kernel {
    fn drop(&mut self) {
        self.sample_local();
        if let Some(bytes)=self.peak_local {
            eprintln!("  [GPU] Sampled VRAM: {:.2} MiB ({} bytes)",bytes as f64/1048576.,bytes);
        }else{eprintln!("  [GPU] Sampled VRAM: unavailable");}
        eprintln!("  [GPU] Transfers: {:.2} MiB up / {:.2} MiB down | {} dispatches",
            self.upload_bytes as f64/1048576.,self.readback_bytes as f64/1048576.,self.dispatches);
        eprintln!("        upload_bytes={} readback_bytes={}",self.upload_bytes,self.readback_bytes);
        if self.resident.is_some(){
            let hit_rate=100.*self.cache_hits as f64/(self.cache_hits+self.cache_misses).max(1) as f64;
            eprintln!("  [GPU] Cache: {:.1}% hits ({} hit / {} miss) | {} replay updates",
                hit_rate,self.cache_hits,self.cache_misses,self.resident_steps);
        }
    }
}

// Exact IEEE binary16 expansion (including subnormal and nonfinite values).
fn half(x:u16)->f32{
    let sign=(u32::from(x&0x8000))<<16;
    let e=(x>>10)&31;let m=u32::from(x&1023);
    let bits=match e {
        0 if m==0=>sign,
        0=>{let shift=m.leading_zeros()-21;sign|((113-shift)<<23)|(((m<<shift)&1023)<<13)},
        31=>sign|0x7f800000|(m<<13),
        _=>sign|((u32::from(e)+112)<<23)|(m<<13),
    };
    f32::from_bits(bits)
}
#[cfg(test)]
#[test]
fn packed_half_expansion(){
    assert_eq!(half(0x3c00),1.);
    assert_eq!(half(0xc000),-2.);
    assert_eq!(half(1),2f32.powi(-24));
    assert_eq!(half(0x03ff),1023.*2f32.powi(-24));
    assert!(half(0x7c00).is_infinite());
    assert!(half(0x7e00).is_nan());
}

// Same adapter query and SDK interface IDs as the existing projection example.
unsafe fn local_bytes(device: &Com) -> Option<u64> {
    let dxgi = [0x54ec77fau32, 0x44e61377, 0xfd88328c, 0x4cc8445f];
    let iid3 = [0x645967a4u32, 0x43101392, 0x538098a7, 0xfd933ece];
    let (mut d, mut a, mut a3) = (Com::default(), Com::default(), Com::default());
    if method!(device,0,(*const u32,*mut Raw)->Status)(device.0, dxgi.as_ptr(), &mut d.0) < 0
        || method!(d,7,(*mut Raw)->Status)(d.0, &mut a.0) < 0
        || method!(a,0,(*const u32,*mut Raw)->Status)(a.0, iid3.as_ptr(), &mut a3.0) < 0 {
        return None;
    }
    let mut info = [0u64; 4];
    let status = method!(a3,14,(u32,u32,*mut u64)->Status)(a3.0, 0, 0, info.as_mut_ptr());
    (status >= 0).then_some(info[1])
}

fn dispatch_buckets(counts:&[usize])->Vec<(usize,usize,usize)> {
    let mut start=0;
    let mut out=Vec::with_capacity(4);
    for upper in [8,32,128,512] {
        let end=start+counts[start..].partition_point(|&n|n<=upper);
        if end>start {out.push((start,end-start,counts[end-1]));}
        start=end;
    }
    out
}

#[cfg(test)]
#[test]
fn record_buckets_cover_sorted_groups() {
    assert_eq!(dispatch_buckets(&[1,3,8,9,31,128,512]),
        vec![(0,3,8),(3,2,31),(5,1,128),(6,1,512)]);
    assert_eq!(dispatch_buckets(&[20,21]),vec![(0,2,21)]);
}
