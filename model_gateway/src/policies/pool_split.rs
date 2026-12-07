//! Request-scoped companions of the heterogeneous Prefill pool split
//! (`CacheAwarePolicy::long_pool_split_candidates_with_config`).
//!
//! Two things live here:
//!
//! * **Lane hints.** An upstream admission layer that already accounted a
//!   request against a long-prefill budget can name the pool the request
//!   belongs to with the `x-lane` header (`S` for the main pool, `GL` / `BL`
//!   for the long pool). With `SMG_LANE_HEADER=on` the split honours the hint
//!   instead of its own uncached estimate, and a pinned long request is not
//!   spilled by the long pool's overflow cap: the admission layer owns that
//!   bound. Without the header, or with the switch off, the split behaves as
//!   before.
//! * **The decision.** The split records the pool it chose, why, and the
//!   uncached estimate it judged by, in a task-local the PD route scopes
//!   around one request ([`scope`]). The route then states the decision on
//!   its response ([`apply_headers`]) so the caller can compare its own
//!   estimate with the router's.

use std::{cell::Cell, future::Future};

use http::{HeaderMap, HeaderName, HeaderValue};
use tokio::task::futures::TaskLocalFuture;

/// Request header carrying the admission layer's lane.
pub const LANE_HEADER: &str = "x-lane";
/// Response header: the router's uncached estimate, in tokens.
pub const ESTIMATED_UNCACHED_HEADER: &str = "x-smg-estimated-uncached";
/// Response header: the unit the estimate was measured in before conversion.
pub const ESTIMATE_UNIT_HEADER: &str = "x-smg-est-unit";
/// Response header: the Prefill pool the request was placed in.
pub const POOL_HEADER: &str = "x-smg-pool";
/// Response header: why the request was placed in that pool.
pub const SPLIT_HEADER: &str = "x-smg-split";

/// The pool a lane hint asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneHint {
    /// The main (short / warm) Prefill pool.
    Main,
    /// The long-cold Prefill pool.
    Long,
}

/// Read the lane hint of a request. Unknown values are no hint.
pub fn lane_hint(headers: Option<&HeaderMap>) -> Option<LaneHint> {
    let value = headers?.get(LANE_HEADER)?.to_str().ok()?.trim();
    if value.eq_ignore_ascii_case("GL") || value.eq_ignore_ascii_case("BL") {
        Some(LaneHint::Long)
    } else if value.eq_ignore_ascii_case("S") || value.eq_ignore_ascii_case("E") {
        Some(LaneHint::Main)
    } else {
        None
    }
}

/// The Prefill pool a request was placed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitPool {
    Main,
    Long,
    /// One side of the split had no healthy worker; the whole healthy set
    /// was used.
    Degraded,
}

impl SplitPool {
    fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Long => "long",
            Self::Degraded => "degraded",
        }
    }
}

/// Why the split placed a request where it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitReason {
    /// The lane hint named the pool.
    Pinned,
    /// The lane hint named the long pool, which had no healthy worker.
    Fallback,
    /// The lane hint named the long pool, but the request was mostly cached
    /// and went to the main pool (`SMG_LANE_DEMOTE_BELOW_TOKENS`).
    Demoted,
    /// The uncached estimate reached the threshold.
    Heavy,
    /// Heavy, but every long worker was at its overflow cap.
    Spillover,
    /// Below the threshold.
    Normal,
    /// Below the threshold; the busy main pool borrowed idle long workers.
    Borrowed,
    /// One side of the split had no healthy worker.
    Degraded,
}

impl SplitReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pinned => "pinned",
            Self::Fallback => "fallback",
            Self::Demoted => "demoted",
            Self::Heavy => "heavy",
            Self::Spillover => "spillover",
            Self::Normal => "normal",
            Self::Borrowed => "borrowed",
            Self::Degraded => "degraded",
        }
    }
}

/// The unit the router measured the request in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateUnit {
    Tokens,
    Bytes,
}

impl EstimateUnit {
    fn as_str(self) -> &'static str {
        match self {
            Self::Tokens => "tokens",
            Self::Bytes => "bytes",
        }
    }
}

/// One split decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitDecision {
    pub pool: SplitPool,
    pub reason: SplitReason,
    /// The uncached (or whole-prompt, in prompt mode) size the split judged
    /// by, in tokens.
    pub estimated_tokens: usize,
    pub unit: EstimateUnit,
}

tokio::task_local! {
    static DECISION: Cell<Option<SplitDecision>>;
}

/// Run `fut` with a slot for the split decision of the request it serves.
pub fn scope<F: Future>(fut: F) -> TaskLocalFuture<Cell<Option<SplitDecision>>, F> {
    DECISION.scope(Cell::new(None), fut)
}

/// Record the split decision of the current request. A later selection of
/// the same request (a retry, an admission re-run) overwrites it, so the
/// slot holds the decision of the pick that was sent. Outside a [`scope`]
/// this does nothing.
pub fn record(decision: SplitDecision) {
    let _ = DECISION.try_with(|slot| slot.set(Some(decision)));
}

/// The split decision of the current request, if one was recorded.
pub fn current() -> Option<SplitDecision> {
    DECISION.try_with(Cell::get).ok().flatten()
}

/// State the current request's split decision on its response headers.
pub fn apply_headers(headers: &mut HeaderMap) {
    let Some(decision) = current() else {
        return;
    };
    headers.insert(
        HeaderName::from_static(ESTIMATED_UNCACHED_HEADER),
        HeaderValue::from(decision.estimated_tokens as u64),
    );
    headers.insert(
        HeaderName::from_static(ESTIMATE_UNIT_HEADER),
        HeaderValue::from_static(decision.unit.as_str()),
    );
    headers.insert(
        HeaderName::from_static(POOL_HEADER),
        HeaderValue::from_static(decision.pool.as_str()),
    );
    headers.insert(
        HeaderName::from_static(SPLIT_HEADER),
        HeaderValue::from_static(decision.reason.as_str()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_lane(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(LANE_HEADER, HeaderValue::from_str(value).unwrap());
        headers
    }

    #[test]
    fn lane_hint_reads_known_lanes_only() {
        assert_eq!(lane_hint(Some(&with_lane("GL"))), Some(LaneHint::Long));
        assert_eq!(lane_hint(Some(&with_lane("bl"))), Some(LaneHint::Long));
        assert_eq!(lane_hint(Some(&with_lane(" S "))), Some(LaneHint::Main));
        assert_eq!(lane_hint(Some(&with_lane("E"))), Some(LaneHint::Main));
        assert_eq!(lane_hint(Some(&with_lane("long"))), None);
        assert_eq!(lane_hint(Some(&HeaderMap::new())), None);
        assert_eq!(lane_hint(None), None);
    }

    #[test]
    fn record_outside_scope_is_a_no_op() {
        record(SplitDecision {
            pool: SplitPool::Long,
            reason: SplitReason::Pinned,
            estimated_tokens: 1,
            unit: EstimateUnit::Tokens,
        });
        assert_eq!(current(), None);
        let mut headers = HeaderMap::new();
        apply_headers(&mut headers);
        assert!(headers.is_empty());
    }

    #[tokio::test]
    async fn last_decision_in_scope_is_stated() {
        let headers = scope(async {
            record(SplitDecision {
                pool: SplitPool::Main,
                reason: SplitReason::Spillover,
                estimated_tokens: 10,
                unit: EstimateUnit::Bytes,
            });
            // A retry selects again: the decision that was sent wins.
            record(SplitDecision {
                pool: SplitPool::Long,
                reason: SplitReason::Pinned,
                estimated_tokens: 70_000,
                unit: EstimateUnit::Bytes,
            });
            let mut headers = HeaderMap::new();
            apply_headers(&mut headers);
            headers
        })
        .await;
        assert_eq!(headers[ESTIMATED_UNCACHED_HEADER], "70000");
        assert_eq!(headers[ESTIMATE_UNIT_HEADER], "bytes");
        assert_eq!(headers[POOL_HEADER], "long");
        assert_eq!(headers[SPLIT_HEADER], "pinned");
    }
}
