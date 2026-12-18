//! Compile-only checks for backend operator-resolution bounds used by dependent projects.
//! These two nested-operator bound shapes must build on every supported architecture:
//! on x86 they are discharged through the Avx2 resolve chain, and on ARM through the Neon
//! placeholder chain (`AutoSelect` delegates to whichever inner backend exists). The test
//! bodies perform no work, so running them is harmless even where the backend itself is a
//! placeholder (see `Neon::new`).

use simdoperator::backend::autoselect::AutoSelect;
use simdoperator::backend::common::{AddOperator, DemoteOperator, ShrOperator, UnaryInputOperator};
use simdoperator::traits::{SimdCombinationQueryVector, SimdUnaryCombinationQueryVector};

fn assert_unary_resolution_bounds<BE>()
    where BE: SimdUnaryCombinationQueryVector<DemoteOperator<ShrOperator<UnaryInputOperator<i32>, i32>, i8>, i32, i8> {
}
fn assert_binary_resolution_bounds<BE>()
    where BE: SimdCombinationQueryVector<DemoteOperator<ShrOperator<AddOperator<i32, i8, i32>, i32>, i8>, i32, i8, i8> {
}

#[test]
fn autoselect_satisfies_operator_resolution_bounds() {
    assert_unary_resolution_bounds::<AutoSelect>();
    assert_binary_resolution_bounds::<AutoSelect>();
}

#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
#[test]
fn neon_satisfies_operator_resolution_bounds() {
    use simdoperator::backend::neon::Neon;
    assert_unary_resolution_bounds::<Neon>();
    assert_binary_resolution_bounds::<Neon>();
}
