//! Replays the ONNX calls recorded by capture_and_replay.py on the same
//! onnxruntime.dll, and times only the session runs.
//!
//!     ORT_DYLIB_PATH=<venv>/.../onnxruntime.dll replay cpu|gpu [reps]

use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

use ndarray::{ArrayD, IxDyn};
use ndarray_npy::read_npy;
use ort::{
    AsPointer,
    session::{builder::GraphOptimizationLevel, Session, SessionInputValue},
    value::Tensor,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let gpu = args.get(1).map(|s| s == "gpu").unwrap_or(false);
    let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);

    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let calls = here.join("calls");
    let models = PathBuf::from(std::env::var("USERPROFILE")?).join(".cache/supertonic3/onnx");
    let manifest: serde_json::Value = serde_json::from_str(&fs::read_to_string(calls.join("manifest.json"))?)?;
    let rec = manifest.as_array().unwrap();

    ort::init_from(std::env::var("ORT_DYLIB_PATH")?)?.commit();
    eprintln!("stage: ort loaded");

    let t0 = Instant::now();
    let mut sessions: BTreeMap<String, Session> = BTreeMap::new();
    for r in rec {
        let m = r["model"].as_str().unwrap().to_string();
        if sessions.contains_key(&m) {
            continue;
        }
        let bare = std::env::var("SPIKE_BARE").is_ok();
        let mut b = Session::builder()?;
        if !bare {
            b = b.with_optimization_level(GraphOptimizationLevel::All)?.with_parallel_execution(false)?;
        }
        if gpu {
            if !bare {
                b = b.with_memory_pattern(false)?;
            }
            // ort rc.13 asks GetExecutionProviderApi("DML") for version 0, which
            // ONNX Runtime 1.24 refuses; ask for the real API version instead.
            append_dml(&mut b)?;
        }
        eprintln!("stage: builder ready for {m}");
        let s = b.commit_from_file(models.join(format!("{m}.onnx")))?;
        sessions.insert(m, s);
    }
    let load_s = t0.elapsed().as_secs_f64();

    // Load every recorded input once, as f32 or i64 arrays.
    enum Arr {
        F(ArrayD<f32>),
        I(ArrayD<i64>),
    }
    let mut feeds: Vec<(String, Vec<(String, Arr)>)> = Vec::new();
    for r in rec {
        let mut v = Vec::new();
        for (k, spec) in r["inputs"].as_object().unwrap() {
            let p = calls.join(spec["file"].as_str().unwrap());
            let a = match spec["dtype"].as_str().unwrap() {
                "int64" => Arr::I(read_npy(&p)?),
                _ => Arr::F(read_npy(&p)?),
            };
            v.push((k.clone(), a));
        }
        feeds.push((r["model"].as_str().unwrap().to_string(), v));
    }

    let pass = |sessions: &mut BTreeMap<String, Session>| -> Result<(), Box<dyn std::error::Error>> {
        for (m, inputs) in &feeds {
            let mut vals: Vec<(std::borrow::Cow<str>, SessionInputValue)> = Vec::new();
            for (k, a) in inputs {
                let v: SessionInputValue = match a {
                    Arr::F(x) => Tensor::from_array(x.clone().into_dimensionality::<IxDyn>()?)?.into(),
                    Arr::I(x) => Tensor::from_array(x.clone().into_dimensionality::<IxDyn>()?)?.into(),
                };
                vals.push((k.clone().into(), v));
            }
            let s = sessions.get_mut(m).unwrap();
            let _out = s.run(vals)?;
        }
        Ok(())
    };

    eprintln!("stage: sessions loaded");
    pass(&mut sessions)?; // warm-up, not timed
    let mut times = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        pass(&mut sessions)?;
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if reps % 2 == 1 { times[reps / 2] } else { (times[reps / 2 - 1] + times[reps / 2]) / 2.0 };
    let (ws, pv) = mem_mb();
    eprintln!("mem after run: ws={ws:.1} priv={pv:.1}");
    println!(
        "{{\"lang\": \"rust\", \"ws_mb\": {ws:.1}, \"priv_mb\": {pv:.1}, \"mode\": \"{}\", \"calls\": {}, \"load_s\": {:.3}, \"reps\": {}, \"median_s\": {:.4}, \"min_s\": {:.4}, \"max_s\": {:.4}}}",
        if gpu { "gpu" } else { "cpu" }, rec.len(), load_s, reps, median, times[0], times[reps - 1]
    );
    Ok(())
}

fn append_dml(b: &mut ort::session::builder::SessionBuilder) -> Result<(), Box<dyn std::error::Error>> {
    use std::ffi::c_void;
    let api = ort::api();
    let mut p: *const c_void = std::ptr::null();
    let st = unsafe { (api.GetExecutionProviderApi)(c"DML".as_ptr(), ort::sys::ORT_API_VERSION.max(24), &mut p) };
    if !st.0.is_null() {
        let msg = unsafe { std::ffi::CStr::from_ptr((api.GetErrorMessage)(st.0)) }.to_string_lossy().into_owned();
        return Err(format!("GetExecutionProviderApi(DML) failed: {msg}").into());
    }
    if p.is_null() {
        return Err("GetExecutionProviderApi(DML) returned null".into());
    }
    let dml = unsafe { &*(p as *const ort::sys::OrtDmlApi) };
    let st = unsafe { (dml.SessionOptionsAppendExecutionProvider_DML)(b.ptr_mut(), 0) };
    if !st.0.is_null() {
        return Err("SessionOptionsAppendExecutionProvider_DML failed".into());
    }
    Ok(())
}

#[repr(C)]
#[derive(Default)]
struct Pmc { cb: u32, faults: u32, peak_ws: usize, ws: usize, a: usize, b: usize, c: usize, d: usize, pagefile: usize, peak_pagefile: usize, private: usize }
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn K32GetProcessMemoryInfo(h: *mut std::ffi::c_void, p: *mut Pmc, cb: u32) -> i32;
}
fn mem_mb() -> (f64, f64) {
    let mut p = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) };
    (p.ws as f64 / 1048576.0, p.private as f64 / 1048576.0)
}
