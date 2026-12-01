use super::*;

/// Records the level each sample chose and answers a `tmml` with `level`.
struct LodProbe {
    calls: RefCell<Vec<(SampleAt, Lod)>>,
    level: [f32; 2],
}

impl LodProbe {
    fn new(level: [f32; 2]) -> LodProbe {
        LodProbe {
            calls: RefCell::new(Vec::new()),
            level,
        }
    }
}

impl TextureSource for LodProbe {
    fn sample(&self, handle: u32, _u: f32, _v: f32, _layer: u32) -> ShaderResult<[f32; 4]> {
        Err(fault(format!("sample of {handle:#x} bypassed sample_at")))
    }

    fn sample_at(&self, _handle: u32, at: SampleAt, lod: Lod) -> ShaderResult<[f32; 4]> {
        self.calls.borrow_mut().push((at, lod));
        Ok([0.0; 4])
    }

    fn level_at(&self, _handle: u32, _at: SampleAt, _lod: Lod) -> ShaderResult<[f32; 2]> {
        Ok(self.level)
    }
}

fn tex(lod: LodMode) -> Op {
    Op::Tex {
        dst: 20,
        coords: [0, 1, 2],
        layer: None,
        dref: None,
        offset: None,
        lod,
        handle: 0,
        handle_reg: Some(9),
        dim: TexDim::T2d,
        mask: [true, false, false, false],
    }
}

fn run_alone(op: Op, set: impl FnOnce(&mut Invocation)) -> Vec<(SampleAt, Lod)> {
    let (consts, probe) = (no_consts(), LodProbe::new([0.0; 2]));
    let mut inv = Invocation::new();
    inv.set_reg_f32(0, 0.5);
    inv.set_reg_f32(1, 0.25);
    set(&mut inv);
    inv.execute(&prog(&[op, Op::Exit]), &Env::new(&consts, &probe))
        .unwrap();
    probe.calls.into_inner()
}

/// `.LZ` is level 0, `.LL` and `.LB` read a float register, and `txd` its four derivatives.
#[test]
fn a_sample_takes_the_level_its_mode_names() {
    let at = SampleAt::Plane {
        u: 0.5,
        v: 0.25,
        layer: 0,
    };
    let sampled = |op, set: &dyn Fn(&mut Invocation)| run_alone(op, |inv| set(inv));
    assert_eq!(
        sampled(tex(LodMode::Zero), &|_| {}),
        [(at, Lod::Level(0.0))]
    );
    assert_eq!(
        sampled(tex(LodMode::Level(7)), &|inv| inv.set_reg_f32(7, 2.5)),
        [(at, Lod::Level(2.5))]
    );
    // Alone, an implicit sample has no neighbours to difference, so it reads level 0 and a bias
    // is the level.
    assert_eq!(
        sampled(tex(LodMode::Implicit), &|_| {}),
        [(at, Lod::Level(0.0))]
    );
    assert_eq!(
        sampled(tex(LodMode::Bias(7)), &|inv| inv.set_reg_f32(7, -1.5)),
        [(at, Lod::Level(-1.5))]
    );
    // dudx, dudy, dvdx, dvdy.
    let gradient = sampled(tex(LodMode::Gradient(10)), &|inv| {
        for (i, d) in [0.1f32, 0.2, 0.3, 0.4].into_iter().enumerate() {
            inv.set_reg_f32(10 + i as u8, d);
        }
    });
    assert_eq!(
        gradient,
        [(
            at,
            Lod::Gradient {
                dx: [0.1, 0.3, 0.0],
                dy: [0.2, 0.4, 0.0],
                bias: 0.0,
            }
        )]
    );
}

/// A `texs` `.LL` reads its level from `b`, and a `.LZ` form is level 0.
#[test]
fn a_texs_takes_its_level_from_its_encoding() {
    let texs = |lod| Op::Texs {
        dst: 20,
        dst2: RZ,
        coords: [0, 1, RZ],
        dref: None,
        lod,
        handle: 0,
        dim: TexDim::T2d,
        mask: [true, false, false, false],
        f16: false,
    };
    let at = SampleAt::Plane {
        u: 0.5,
        v: 0.25,
        layer: 0,
    };
    assert_eq!(
        run_alone(texs(LodMode::Level(7)), |inv| inv.set_reg_f32(7, 3.0)),
        [(at, Lod::Level(3.0))]
    );
    assert_eq!(
        run_alone(texs(LodMode::Zero), |_| {}),
        [(at, Lod::Level(0.0))]
    );
}

/// The lanes of a quad run in lock-step; an implicit sample waits for all four, and each lane's
/// footprint is the difference to its neighbour along x (the lane with the other low bit) and
/// along y (the other second bit), the same sign in both lanes of the pair.
#[test]
fn a_quad_samples_with_the_differences_of_its_coordinates() {
    let program = prog(&[tex(LodMode::Implicit), Op::Exit]);
    let (consts, probe) = (no_consts(), LodProbe::new([0.0; 2]));
    let mut env = Env::new(&consts, &probe);
    env.special.derivatives = true;
    let u = [0.0f32, 0.25, 0.0, 0.5];
    let v = [0.0f32, 0.0, 1.0, 1.0];
    let mut lanes: [Invocation; 4] = std::array::from_fn(|lane| {
        let mut inv = Invocation::new();
        inv.set_reg_f32(0, u[lane]);
        inv.set_reg_f32(1, v[lane]);
        inv.begin();
        inv
    });
    let mut running = [true; 4];
    while running.iter().any(|&r| r) {
        let mut waiting = false;
        for (lane, inv) in lanes.iter_mut().enumerate() {
            if !running[lane] {
                continue;
            }
            env.special.lane = lane as u32;
            match inv.resume(&program, &env).unwrap() {
                Halt::Exited => running[lane] = false,
                Halt::Warp => waiting = true,
                Halt::Barrier => panic!("no barrier here"),
            }
        }
        if waiting {
            resolve_warp(&mut lanes);
        }
    }
    let calls = probe.calls.into_inner();
    assert_eq!(
        calls.len(),
        4,
        "one sample a lane, none before the quad agreed"
    );
    let gradient = |dx: f32, dy: f32| Lod::Gradient {
        dx: [dx, 0.0, 0.0],
        dy: [0.0, dy, 0.0],
        bias: 0.0,
    };
    // Lanes run in order, so the calls are too. Row 0 differs along x by 0.25, row 1 by 0.5;
    // both columns differ along y by 1.0.
    let want = [
        gradient(0.25, 1.0),
        gradient(0.25, 1.0),
        gradient(0.5, 1.0),
        gradient(0.5, 1.0),
    ];
    for (lane, ((at, lod), want)) in calls.iter().zip(want).enumerate() {
        let SampleAt::Plane { u: got, .. } = at else {
            panic!("a plane sample")
        };
        assert_eq!(*got, u[lane]);
        let (Lod::Gradient { dx, dy, bias }, Lod::Gradient { dx: wx, dy: wy, .. }) = (lod, want)
        else {
            panic!("a gradient, not {lod:?}")
        };
        assert_eq!((dx[0], dy[1], *bias), (wx[0], wy[1], 0.0), "lane {lane}");
    }
}

/// `tmml` answers the raw level of detail and the level the source says a sample reads, as 8.8
/// fixed point, in the registers its mask names.
#[test]
fn a_tmml_answers_the_levels_in_fixed_point() {
    let tmml = |mask| Op::Tmml {
        dst: 20,
        mask,
        coords: [0, 1, 2],
        layer: None,
        handle: 0,
        handle_reg: Some(9),
        dim: TexDim::T2d,
    };
    let answer = |mask| {
        let (consts, probe) = (no_consts(), LodProbe::new([2.25, 1.5]));
        let mut inv = Invocation::new();
        inv.set_reg(20, 7);
        inv.set_reg(21, 7);
        inv.execute(&prog(&[tmml(mask), Op::Exit]), &Env::new(&consts, &probe))
            .unwrap();
        [inv.reg(20), inv.reg(21)]
    };
    assert_eq!(answer([false, true]), [384, 7]);
    assert_eq!(answer([true, false]), [576, 7]);
    assert_eq!(answer([true, true]), [576, 384]);
}
