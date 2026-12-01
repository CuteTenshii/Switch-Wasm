//! Completing shuffles and votes across a warp.

use super::*;

/// Hardware warp width, which `shfl` clamps and segment masks are written against.
pub const WARP_LANES: usize = 32;

/// Complete every shuffle and vote a warp (in lane order) is suspended on, reading
/// all sources before writing. A shuffle to a lane the clamp allows but the warp
/// lacks reads the caller's own value. Votes count only lanes that reached the same
/// vote: lanes stopped at another are on another path, which hardware runs apart.
pub fn resolve_warp(warp: &mut [Invocation]) {
    let requests: Vec<Option<Exchange>> = warp
        .iter_mut()
        .map(|invocation| invocation.exchange.take())
        .collect();
    // Each lane's voters and ballot: those of the lanes stopped at its instruction.
    let tally = |lane: usize| {
        let (mut voters, mut ballot) = (0u32, 0u32);
        for (peer, request) in requests.iter().enumerate() {
            if let Some(Exchange::Vote(vote)) = request {
                if warp[peer].pc() == warp[lane].pc() {
                    voters |= 1 << peer;
                    ballot |= u32::from(vote.holds) << peer;
                }
            }
        }
        (voters, ballot)
    };
    let answers: Vec<Option<(u8, u8, u32, bool)>> = requests
        .iter()
        .enumerate()
        .map(|(lane, request)| match *request {
            None => None,
            Some(Exchange::Shuffle(shuffle)) => {
                let (from, in_bounds) = shuffle_source(shuffle, lane as u32);
                let value = match warp.get(from as usize).filter(|_| in_bounds) {
                    Some(peer) => peer.reg(shuffle.src),
                    None => warp[lane].reg(shuffle.src),
                };
                Some((shuffle.dst, shuffle.pred, value, in_bounds))
            }
            Some(Exchange::Coordinates(_)) => None,
            Some(Exchange::Vote(vote)) => {
                let (voters, ballot) = tally(lane);
                let verdict = match vote.mode {
                    VoteMode::All => ballot == voters,
                    VoteMode::Any => ballot != 0,
                    VoteMode::Eq => ballot == 0 || ballot == voters,
                };
                Some((vote.dst, vote.pred, ballot, verdict))
            }
        })
        .collect();
    for (lane, request) in requests.iter().enumerate() {
        if let Some(Exchange::Coordinates(own)) = *request {
            let along = |step: usize| {
                let peer = lane ^ step;
                let Some(Exchange::Coordinates(theirs)) = requests.get(peer).copied().flatten()
                else {
                    return [0.0; 3];
                };
                if warp[peer].pc() != warp[lane].pc() {
                    return [0.0; 3];
                }
                let sign = if lane & step == 0 { 1.0 } else { -1.0 };
                std::array::from_fn(|axis| sign * (theirs[axis] - own[axis]))
            };
            warp[lane].footprint = Some(Footprint {
                dx: along(1),
                dy: along(2),
            });
        }
    }
    for (invocation, answer) in warp.iter_mut().zip(answers) {
        let Some((dst, pred, value, flag)) = answer else {
            continue;
        };
        invocation.set_reg(dst, value);
        invocation.set_pred(pred, flag);
    }
}

/// Which lane `shuffle` reads from `lane`, and whether it was within bounds.
fn shuffle_source(shuffle: Shuffle, lane: u32) -> (u32, bool) {
    let clamp = (shuffle.mask & 0x1f) as i32;
    let segment = ((shuffle.mask >> 8) & 0x1f) as i32;
    let lane = lane as i32;
    let index = shuffle.index as i32;
    let floor = lane & segment;
    let ceiling = floor | (clamp & !segment);
    let (from, in_bounds) = match shuffle.mode {
        ShflMode::Idx => {
            let from = (index & !segment) | floor;
            (from, from <= ceiling)
        }
        // `up` is bounded from below by the segment floor.
        ShflMode::Up => {
            let from = lane - index;
            (from, from >= ceiling)
        }
        ShflMode::Down => {
            let from = lane + index;
            (from, from <= ceiling)
        }
        ShflMode::Bfly => {
            let from = lane ^ index;
            (from, from <= ceiling)
        }
    };
    (from.max(0) as u32, in_bounds && from >= 0)
}
