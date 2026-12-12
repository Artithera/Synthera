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
cbuffer DispatchBounds : register(b0) {
    uint max_records;
    uint3 padding;
};
groupshared float lhs[8][8];
groupshared float rhs[8][8];
groupshared float scaled_lhs[8][8];

// The loop bound is dispatch-uniform constant-buffer data, not UAV data.
// Per-group record counts guard only loads, arithmetic and stores, never
// barriers. Padded lanes participate in every synchronization.
[numthreads(8,8,1)]
void head_main(uint3 id:SV_DispatchThreadID,uint3 local:SV_GroupThreadID,uint3 group:SV_GroupID) {
    uint w=(uint)v[0], h=1+5*group.z, n=(uint)v[h];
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
    if(row<256 && j<w) v[outhead+row*w+j]=sum;
}

[numthreads(8,8,1)]
void state_main(uint3 id:SV_DispatchThreadID,uint3 local:SV_GroupThreadID,uint3 group:SV_GroupID) {
    uint w=(uint)v[0], h=1+5*group.z, n=(uint)v[h];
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
        if(j<w) rhs[y][x]=v[weights+(base+y)*w+j];
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint k=0;k<8;k++) {
            sum+=lhs[y][k]*rhs[k][x];
            scaled+=scaled_lhs[y][k]*rhs[k][x];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(row<n && j<w) {
        v[outstate+row*2*w+j]=scaled;
        v[outstate+row*2*w+w+j]=sum;
    }
}";

fn compile(entry: &std::ffi::CStr) -> Result<Com> {
    let (mut blob, mut errors) = (Com::default(), Com::default());
    unsafe {
        let status = D3DCompile(HLSL.as_ptr(), HLSL.len(), null(), null_mut(), null_mut(),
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
    compile(c"head_main")?;
    compile(c"state_main")?;
    Ok(())
}

pub(crate) struct Kernel {
    device: Com,
    context: Com,
    head_shader: Com,
    state_shader: Com,
    bounds: Com,
    storage: Com,
    staging: Com,
    view: Com,
    capacity: usize,
    pending: usize,
    peak_local: Option<u64>,
}
impl Kernel {
    pub fn new() -> Result<Self> {
        let (mut device, mut context, mut bounds) =
            (Com::default(), Com::default(), Com::default());
        // Hardware driver only. WARP software execution is not selected.
        unsafe {
            check(D3D11CreateDevice(null_mut(), 1, null_mut(), 0, &0xb000, 1, 7,
                &mut device.0, null_mut(), &mut context.0), "D3D11 hardware device")?;
            let desc = Buffer { bytes: 16, usage: 0, bind: 4, cpu: 0, misc: 0, stride: 0 };
            check(method!(device,3,(*const Buffer,*const Data,*mut Raw)->Status)(
                device.0, &desc, null(), &mut bounds.0), "GPU training dispatch constants")?;
        }
        let head_shader = create_shader(&device, c"head_main")?;
        let state_shader = create_shader(&device, c"state_main")?;
        Ok(Self { device, context, head_shader, state_shader, bounds, storage: Com::default(), staging: Com::default(),
            view: Com::default(), capacity: 0, pending: 0, peak_local: None })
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
        self.reserve(data.len())?;
        // SAFETY: buffer region is in bytes and within capacity; the dispatch
        // bounds are checked above. Mapped contents are copied before Unmap.
        unsafe {
            let region = Region { left: 0, top: 0, front: 0, right: (inputs*4) as u32, bottom: 1, back: 1 };
            method!(self.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                self.context.0, self.storage.0, 0, &region, data.as_ptr().cast(), 0, 0);
            method!(self.context,68,(u32,u32,*const Raw,*const u32)->())(
                self.context.0, 0, 1, &self.view.0, null());
            let constants = [records as u32, 0, 0, 0];
            method!(self.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                self.context.0, self.bounds.0, 0, null(), constants.as_ptr().cast(), 0, 0);
            method!(self.context,71,(u32,u32,*const Raw)->())(
                self.context.0, 0, 1, &self.bounds.0);
            let set_shader = method!(self.context,69,(Raw,Raw,u32)->());
            let dispatch = method!(self.context,41,(u32,u32,u32)->());
            set_shader(self.context.0, self.head_shader.0, null_mut(), 0);
            dispatch(self.context.0, width.div_ceil(8) as u32, 32, groups as u32);
            set_shader(self.context.0, self.state_shader.0, null_mut(), 0);
            dispatch(self.context.0, width.div_ceil(8) as u32, records.div_ceil(8) as u32, groups as u32);
            let empty: Raw = null_mut();
            method!(self.context,68,(u32,u32,*const Raw,*const u32)->())(
                self.context.0, 0, 1, &empty, null());
            let output = Region { left: (inputs*4) as u32, top: 0, front: 0,
                right: (data.len()*4) as u32, bottom: 1, back: 1 };
            // Copy only the output range to staging offset zero.
            method!(self.context,46,(Raw,u32,u32,u32,u32,Raw,u32,*const Region)->())(
                self.context.0, self.staging.0, 0, 0, 0, 0, self.storage.0, 0, &output);
        }
        self.pending = data.len()-inputs;
        Ok(())
    }

    pub fn finish(&mut self, output: &mut [f32]) -> Result<()> {
        if self.pending == 0 || output.len() != self.pending {
            return Err("invalid pending GPU training readback".into());
        }
        self.pending = 0;
        unsafe {
            let mut mapped = Data { data: null_mut(), row: 0, depth: 0 };
            check(method!(self.context,14,(Raw,u32,u32,u32,*mut Data)->Status)(
                self.context.0, self.staging.0, 0, 1, 0, &mut mapped), "GPU training map")?;
            output.copy_from_slice(std::slice::from_raw_parts(mapped.data.cast::<f32>(), output.len()));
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
        eprintln!("GPU local process memory (sampled maximum, bytes): {:?}", self.peak_local);
    }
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
