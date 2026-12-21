use super::*;
use wgpu::{util::DeviceExt, *};
pub fn shader(m: usize) -> String {
    format!("const MODE:u32={m}u;\n{}", include_str!("field.wgsl"))
}
fn adapters() -> Vec<Adapter> {
    let api = match std::env::var("TT_API").unwrap_or_default().as_str() {
        "metal" => Backends::METAL,
        "vulkan" => Backends::VULKAN,
        "dx12" => Backends::DX12,
        "" => Backends::PRIMARY,
        _ => panic!("TT_API=metal|vulkan|dx12"),
    };
    Instance::default().enumerate_adapters(api)
}
pub fn list() {
    for (i, a) in adapters().iter().enumerate() {
        println!(
            "{i} {:?} | max threads {} shared {} B",
            a.get_info(),
            a.limits().max_compute_invocations_per_workgroup,
            a.limits().max_compute_workgroup_storage_size
        )
    }
}
pub struct Engine {
    d: Device,
    q: Queue,
    s: Buffer,
    b: BindGroup,
    p: Vec<ComputePipeline>,
    read: Buffer,
    m: usize,
    ts: Option<(QuerySet, Buffer)>,
}
pub fn new(w: &[u32], m: usize) -> Engine {
    let i = std::env::var("TT_ADAPTER")
        .unwrap_or("0".into())
        .parse::<usize>()
        .unwrap();
    let a = adapters()
        .into_iter()
        .nth(i)
        .expect("No adapter. Run devices.");
    assert!(
        !matches!(
            a.get_info().device_type,
            DeviceType::Cpu | DeviceType::Other
        ),
        "Need identified GPU"
    );
    if m == 0 {
        println!("{:?}", a.get_info());
    }
    let f = a.features() & Features::TIMESTAMP_QUERY;
    let (d, q) = pollster::block_on(a.request_device(
        &DeviceDescriptor {
            label: None,
            required_features: f,
            required_limits: Limits::downlevel_defaults(),
        },
        None,
    ))
    .unwrap();
    let weights = d.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(w),
        usage: BufferUsages::STORAGE,
    });
    let buf = |size, usage| {
        d.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let s = buf(
        N as u64 * 4,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    let read = buf(
        N as u64 * 4 + 256,
        BufferUsages::MAP_READ | BufferUsages::COPY_DST,
    );
    let ts = (!f.is_empty()).then(|| {
        (
            d.create_query_set(&QuerySetDescriptor {
                label: None,
                ty: QueryType::Timestamp,
                count: 2,
            }),
            buf(256, BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC),
        )
    });
    let entries = [0, 1].map(|binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage {
                read_only: binding == 0,
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    });
    let b = d.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: weights.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: s.as_entire_binding(),
            },
        ],
    });
    let pl = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let sh = d.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(shader(m).into()),
    });
    let p = STEPS
        .iter()
        .map(|(name, _)| {
            d.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &sh,
                entry_point: name,
            })
        })
        .collect();
    Engine {
        d,
        q,
        s,
        b,
        p,
        read,
        m,
        ts,
    }
}
impl Runner for Engine {
    fn run(&self, input: &[u32], audit: bool) -> (Vec<u32>, f64) {
        let mut enc = self.d.create_command_encoder(&Default::default());
        self.q.write_buffer(&self.s, 0, bytemuck::cast_slice(input));
        {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                label: None,
                timestamp_writes: self.ts.as_ref().map(|(query_set, _)| {
                    ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }
                }),
            });
            pass.set_bind_group(0, &self.b, &[]);
            for (i, (_, n)) in STEPS.iter().enumerate() {
                if (self.m == 0 && i % 2 == 0) || (i == 4 && !audit) {
                    continue;
                }
                pass.set_pipeline(&self.p[i]);
                pass.dispatch_workgroups(*n as u32, 1, 1);
            }
        }
        let (offset, size) = if audit {
            (0, N as u64 * 4)
        } else {
            (1344 * 4, 288 * 4)
        };
        enc.copy_buffer_to_buffer(&self.s, offset, &self.read, 16, size);
        if let Some((ts, r)) = &self.ts {
            enc.resolve_query_set(ts, 0..2, r, 0);
            enc.copy_buffer_to_buffer(r, 0, &self.read, 0, 16);
        }
        self.q.submit([enc.finish()]);
        let sl = self.read.slice(..size + 16);
        let (tx, rx) = std::sync::mpsc::channel();
        sl.map_async(MapMode::Read, move |r| tx.send(r).unwrap());
        self.d.poll(Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let v = sl.get_mapped_range();
        let mut elapsed = 0.;
        if self.ts.is_some() {
            let t: &[u64] = bytemuck::cast_slice(&v[..16]);
            elapsed =
                t[1].saturating_sub(t[0]) as f64 * self.q.get_timestamp_period() as f64 / 1000.;
        }
        let out = bytemuck::cast_slice(&v[16..]).to_vec();
        drop(v);
        self.read.unmap();
        (out, elapsed)
    }
}
