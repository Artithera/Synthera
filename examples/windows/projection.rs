//! Windows FFI for one resident FP32 byte head. Slots and signatures follow
//! d3d11.h, d3dcompiler.h, dxgi.h and dxgi1_4.h in the Windows SDK.
use std::{
    ffi::c_void,
    hint::black_box,
    ptr::{null, null_mut},
    time::Instant,
};

type Raw = *mut c_void;
type Status = i32;
#[repr(C)]
struct Buffer {
    bytes: u32,
    usage: u32,
    bind: u32,
    cpu: u32,
    misc: u32,
    stride: u32,
}
#[repr(C)]
struct Data {
    data: Raw,
    row: u32,
    depth: u32,
}

#[link(name = "d3d11")]
extern "system" {
    fn D3D11CreateDevice(
        adapter: Raw,
        driver: u32,
        software: Raw,
        flags: u32,
        levels: *const u32,
        count: u32,
        sdk: u32,
        device: *mut Raw,
        level: *mut u32,
        context: *mut Raw,
    ) -> Status;
}
#[link(name = "d3dcompiler")]
extern "system" {
    fn D3DCompile(
        source: *const u8,
        size: usize,
        name: *const u8,
        defines: Raw,
        include: Raw,
        entry: *const u8,
        target: *const u8,
        flags: u32,
        flags2: u32,
        code: *mut Raw,
        errors: *mut Raw,
    ) -> Status;
}

// Each nonnull pointer owns one reference from a successful COM output call.
#[derive(Default)]
struct Com(Raw);
macro_rules! method {
    ($obj:expr, $slot:literal, ($($arg:ty),*) -> $ret:ty) => {{
        let table = *($obj.0 as *const *const Raw);
        std::mem::transmute::<Raw,unsafe extern "system" fn(Raw,$($arg),*) -> $ret>(*table.add($slot))
    }};
}
impl Drop for Com {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: All objects here derive from IUnknown. Release is slot 2.
            unsafe {
                method!(self,2,()->u32)(self.0);
            }
        }
    }
}
fn check(code: Status, op: &str) -> Result<(), String> {
    if code < 0 {
        Err(format!("{op} failed ({code:#x})"))
    } else {
        Ok(())
    }
}

// Query the actual device adapter. Older Windows versions may lack Adapter3.
unsafe fn local_bytes(device: &Com) -> Option<u64> {
    let dxgi = [0x54ec77fau32, 0x44e61377, 0xfd88328c, 0x4cc8445f];
    let iid3 = [0x645967a4u32, 0x43101392, 0x538098a7, 0xfd933ece];
    let (mut d, mut a, mut a3) = (Com::default(), Com::default(), Com::default());
    if method!(device,0,(*const u32,*mut Raw)->Status)(device.0, dxgi.as_ptr(), &mut d.0) < 0
        || method!(d,7,(*mut Raw)->Status)(d.0, &mut a.0) < 0
        || method!(a,0,(*const u32,*mut Raw)->Status)(a.0, iid3.as_ptr(), &mut a3.0) < 0
    {
        return None;
    }
    let mut info = [0u64; 4];
    let status = method!(a3,14,(u32,u32,*mut u64)->Status)(a3.0, 0, 0, info.as_mut_ptr());
    (status >= 0).then_some(info[1])
}

const HLSL: &[u8] = br"
RWStructuredBuffer<float> values : register(u0);
[numthreads(64,1,1)]
void main(uint3 row:SV_DispatchThreadID){
    precise float score = 0;
    [unroll] for(uint j=0;j<32;j++) score += values[row.x*32+j]*values[8192+j];
    values[8224+row.x] = score;
}";
const ITEMS: usize = 8224 + 256;
const N: usize = 128;

pub(super) fn run() -> Result<(), String> {
    let mut data = vec![0.0f32; ITEMS];
    for (i, x) in data[..8224].iter_mut().enumerate() {
        *x = ((i * 7919 % 1009) as f32 - 504.) / 1009.;
    }
    let mut reference = [0f32; 256];
    let start = Instant::now();
    for _ in 0..N {
        let input = black_box(&data[..]);
        for (out, row) in reference.iter_mut().zip(input[..8192].chunks_exact(32)) {
            *out = row.iter().zip(&input[8192..8224]).map(|(x, y)| x * y).sum();
        }
        black_box(&reference);
    }
    let cpu = start.elapsed();
    // SAFETY: Only the declared device, immediate context and blob call their
    // respective slots. Input and staging resources have identical byte counts.
    // Threads own distinct outputs. The mapped slice is copied before Unmap.
    unsafe {
        let (mut dev, mut ctx, mut blob, mut shader) = (
            Com::default(),
            Com::default(),
            Com::default(),
            Com::default(),
        );
        check(
            D3D11CreateDevice(
                null_mut(),
                1,
                null_mut(),
                0,
                &0xb000,
                1,
                7,
                &mut dev.0,
                null_mut(),
                &mut ctx.0,
            ),
            "hardware device",
        )?;
        check(
            D3DCompile(
                HLSL.as_ptr(),
                HLSL.len(),
                null(),
                null_mut(),
                null_mut(),
                c"main".as_ptr().cast(),
                c"cs_5_0".as_ptr().cast(),
                0,
                0,
                &mut blob.0,
                null_mut(),
            ),
            "shader compile",
        )?;
        let addr = method!(blob,3,()->Raw)(blob.0);
        let len = method!(blob,4,()->usize)(blob.0);
        check(
            method!(dev,18,(Raw,usize,Raw,*mut Raw)->Status)(
                dev.0,
                addr,
                len,
                null_mut(),
                &mut shader.0,
            ),
            "compute shader",
        )?;
        let bytes = (4 * ITEMS) as u32;
        let storage = Buffer {
            bytes,
            usage: 0,
            bind: 128,
            cpu: 0,
            misc: 64,
            stride: 4,
        };
        let read = Buffer {
            bytes,
            usage: 3,
            bind: 0,
            cpu: 0x20000,
            misc: 0,
            stride: 0,
        };
        let initial = Data {
            data: data.as_mut_ptr().cast(),
            row: 0,
            depth: 0,
        };
        let (mut buf, mut stage, mut view) = (Com::default(), Com::default(), Com::default());
        let create = method!(dev,3,(*const Buffer,*const Data,*mut Raw)->Status);
        check(
            create(dev.0, &storage, &initial, &mut buf.0),
            "resident buffer",
        )?;
        check(
            create(dev.0, &read, null(), &mut stage.0),
            "readback buffer",
        )?;
        check(
            method!(dev,8,(Raw,Raw,*mut Raw)->Status)(dev.0, buf.0, null_mut(), &mut view.0),
            "view",
        )?;
        method!(ctx,68,(u32,u32,*const Raw,*const u32)->())(ctx.0, 0, 1, &view.0, null());
        method!(ctx,69,(Raw,Raw,u32)->())(ctx.0, shader.0, null_mut(), 0);
        let mut measured = local_bytes(&dev);
        let mut output = [0f32; 256];
        let mut step = || -> Result<(), String> {
            method!(ctx,41,(u32,u32,u32)->())(ctx.0, 4, 1, 1);
            method!(ctx,47,(Raw,Raw)->())(ctx.0, stage.0, buf.0);
            let mut mapped = Data {
                data: null_mut(),
                row: 0,
                depth: 0,
            };
            check(
                method!(ctx,14,(Raw,u32,u32,u32,*mut Data)->Status)(
                    ctx.0,
                    stage.0,
                    0,
                    1,
                    0,
                    &mut mapped,
                ),
                "map",
            )?;
            output.copy_from_slice(std::slice::from_raw_parts(
                mapped.data.cast::<f32>().add(8224),
                256,
            ));
            method!(ctx,15,(Raw,u32)->())(ctx.0, stage.0, 0);
            Ok(())
        };
        step()?;
        let start = Instant::now();
        for _ in 0..N {
            step()?;
        }
        let gpu = start.elapsed();
        measured = measured.max(local_bytes(&dev));
        let mut error = 0f32;
        for (x, y) in reference.iter().zip(output) {
            if !y.is_finite() {
                return Err("nonfinite GPU result".into());
            }
            error = error.max((x - y).abs());
        }
        println!("rows=256 width=32 iterations={N} cpu_us={:.3} gpu_round_trip_us={:.3} max_abs={error:.9} local_bytes_sampled={measured:?}",cpu.as_secs_f64()*1e6/N as f64,gpu.as_secs_f64()*1e6/N as f64);
        if error > 1e-5 {
            return Err("projection disagreement".into());
        }
    }
    Ok(())
}
