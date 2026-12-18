//! Implementation of SIMD Operations Using Neon

use std::marker::PhantomData;
use crate::backend::common::{AddOperator, Backend, DemoteOperator, Extent, ScalarAddOperator, ShrOperator, UnaryInputOperator};
use crate::error::InstantiationError;
use crate::traits::{BitsBitAnd, BitsBitOr, BitsBitXor, Mapper, NativeBackend, SimdAddAssignMatrix, SimdAddAssignVector, SimdAddVector, SimdBitAndVector, SimdBitNotVector, SimdBitOrVector, SimdBitXorVector, SimdCombinationQueryVector, SimdConvertMatrix, SimdConvertVector, SimdDemoteVector, SimdDot, SimdLinearCombination, SimdMapVMat, SimdMatMul, SimdMatVec, SimdMulAssignVector, SimdMulVector, SimdOuterProduct, SimdPromoteVector, SimdScalarMulAssignMatrix, SimdScalarMulAssignVector, SimdScalarMulVector, SimdShlVector, SimdShrVector, SimdSubAssignVector, SimdSubVector, SimdUnaryCombinationQueryVector, SimdVMat, SimdBinaryOperator, SimdReg, SimdResolveBinaryOperator, SimdResolvePartialBinaryOperator, SimdResolvePartialUnaryOperator, SimdResolveUnaryOperator, SimdShiftWidth, SimdShr, SimdSplat, SimdUnaryOperator, ToSimdBinaryOperator, ToSimdUnaryOperator};
use crate::{ColumnMajorMatrix, MatrixMutView, MatrixView, OwnedVector, VectorMutView, VectorView};

/// Neon Backend
#[derive(Clone)]
pub struct Neon {

}
impl Backend for Neon {
    /// ARM/NEON environment is not yet supported. Always returns an error to disable this backend.
    #[inline(always)]
    fn new() -> Result<Self,InstantiationError> {
        Err(InstantiationError::NotSupportingError)
    }
}
impl NativeBackend for Neon {}

// The following implementations are placeholders for the ARM/NEON environment.
// Every method panics with `unreachable!()` because this backend is not yet supported (see `Neon::new`).
impl<OP,SL,SR,SO> SimdCombinationQueryVector<OP,SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn combination_query_vector<const N: usize>(
        &self, _l: VectorView<'_, SL, N>, _r: VectorView<'_, SR, N>, _operator: OP
    ) -> OwnedVector<SO,N> {
        unreachable!()
    }
}
impl<OP,SI,SO> SimdUnaryCombinationQueryVector<OP,SI,SO> for Neon {
    #[inline(always)]
    unsafe fn unary_combination_query_vector<const N: usize>(
        &self, _i: VectorView<'_, SI, N>, _operator: OP
    ) -> OwnedVector<SO,N> {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdAddVector<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn add_vector<const N: usize>(&self, _l: VectorView<'_, SL, N>, _r: VectorView<'_, SR, N>) -> OwnedVector<SO, N> {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdSubVector<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn sub_vector<const N: usize>(&self, _l: VectorView<'_, SL, N>, _r: VectorView<'_, SR, N>) -> OwnedVector<SO, N> {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdMulVector<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn mul_vector<const N: usize>(&self, _l: VectorView<'_, SL, N>, _r: VectorView<'_, SR, N>) -> OwnedVector<SO, N> {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdScalarMulVector<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn scalarmul_vector<const N: usize>(&self, _l: VectorView<'_, SL, N>, _r: SR) -> OwnedVector<SO, N> {
        unreachable!()
    }
}
impl<SL,SR> SimdAddAssignVector<SL,SR> for Neon {
    #[inline(always)]
    unsafe fn add_assign_vector<'a,const N: usize>(&self, _l: VectorMutView<'a, SL, N>, _r: VectorView<'_, SR, N>) {
        unreachable!()
    }
}
impl<SL,SR> SimdSubAssignVector<SL,SR> for Neon {
    #[inline(always)]
    unsafe fn sub_assign_vector<'a,const N: usize>(&self, _l: VectorMutView<'a, SL, N>, _r: VectorView<'_, SR, N>) {
        unreachable!()
    }
}
impl<SL,SR> SimdMulAssignVector<SL,SR> for Neon {
    #[inline(always)]
    unsafe fn mul_assign_vector<'a,const N: usize>(&self, _l: VectorMutView<'a, SL, N>, _r: VectorView<'_, SR, N>) {
        unreachable!()
    }
}
impl<SL,SR> SimdScalarMulAssignVector<SL,SR> for Neon {
    #[inline(always)]
    unsafe fn scalarmul_assign_vector<'a, const N: usize>(&self, _l: VectorMutView<'a, SL, N>, _r: SR) {
        unreachable!()
    }
}
impl<S> SimdBitOrVector<S> for Neon
    where S: BitsBitOr {
    #[inline(always)]
    unsafe fn bitor_vector<const N: usize>(&self, _l: VectorView<'_, S, N>, _r: VectorView<'_, <S as BitsBitOr>::Bits, N>) -> OwnedVector<S, N> {
        unreachable!()
    }
}
impl<S> SimdBitAndVector<S> for Neon
    where S: BitsBitAnd {
    #[inline(always)]
    unsafe fn bitand_vector<const N: usize>(&self, _l: VectorView<'_, S, N>, _r: VectorView<'_, <S as BitsBitAnd>::Bits, N>) -> OwnedVector<S, N> {
        unreachable!()
    }
}
impl<S> SimdBitXorVector<S> for Neon
    where S: BitsBitXor {
    #[inline(always)]
    unsafe fn bitxor_vector<const N: usize>(&self, _l: VectorView<'_, S, N>, _r: VectorView<'_, <S as BitsBitXor>::Bits, N>) -> OwnedVector<S, N> {
        unreachable!()
    }
}
impl<S> SimdBitNotVector<S> for Neon {
    #[inline(always)]
    unsafe fn bitnot_vector<const N: usize>(&self, _v: VectorView<'_, S, N>) -> OwnedVector<S, N> {
        unreachable!()
    }
}
impl<S> SimdShlVector<S> for Neon {
    #[inline(always)]
    unsafe fn shl_vector<const N: usize>(&self, _v: VectorView<'_, S, N>, _w: usize) -> OwnedVector<S, N> {
        unreachable!()
    }
}
impl<S> SimdShrVector<S> for Neon {
    #[inline(always)]
    unsafe fn shr_vector<const N: usize>(&self, _v: VectorView<'_, S, N>, _w: usize) -> OwnedVector<S, N> {
        unreachable!()
    }
}
impl<SS,SD> SimdPromoteVector<SS,SD> for Neon {
    #[inline(always)]
    unsafe fn promotion_vector<const N: usize>(&self, _s: VectorView<'_, SS, N>) -> OwnedVector<SD, N> {
        unreachable!()
    }
}
impl<SS,SD> SimdDemoteVector<SS,SD> for Neon {
    #[inline(always)]
    unsafe fn demotion_vector<const N: usize>(&self, _s: VectorView<'_, SS, N>) -> OwnedVector<SD, N> {
        unreachable!()
    }
}
impl<SS,SD> SimdConvertVector<SS,SD> for Neon {
    #[inline(always)]
    unsafe fn convert_vector<const N: usize>(&self, _s: VectorView<'_, SS, N>) -> OwnedVector<SD, N> {
        unreachable!()
    }
}
impl<SL,SR> SimdScalarMulAssignMatrix<SL,SR> for Neon {
    #[inline(always)]
    unsafe fn scalar_mul_assign_matrix<'a, const N: usize, const M: usize>(&self, _l: MatrixMutView<'a, SL, N, M>, _r: SR) {
        unreachable!()
    }
}
impl<SL,SR> SimdAddAssignMatrix<SL,SR> for Neon {
    #[inline(always)]
    unsafe fn add_assign_matrix<'a, const N: usize, const M: usize>(&self, _l: MatrixMutView<'a, SL, N, M>, _r: MatrixView<'_, SR, N, M>) {
        unreachable!()
    }
}
impl<SS,SD> SimdConvertMatrix<SS,SD> for Neon {
    #[inline(always)]
    unsafe fn convert_matrix<'a, const N: usize, const M: usize>(&self, _s: MatrixView<'_, SS, N, M>, _acc: MatrixMutView<'a, SD, N, M>) {
        unreachable!()
    }
}
impl<SL,SR,C> SimdLinearCombination<SL,SR,C> for Neon {
    #[inline(always)]
    unsafe fn linear_combination<'a, 'b, const N: usize>(&self, _acc: VectorMutView<'b, SL, N>, _lines: &'a [(VectorView<'a, SR, N>, C)]) {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdDot<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn dot<const N: usize>(&self, _l: &VectorView<'_, SL, N>, _r: VectorView<'_, SR, N>) -> SO {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdMatVec<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn matvec<const N: usize, const K: usize>(&self, _l: MatrixView<'_, SL, N, K>, _r: VectorView<'_, SR, K>, _o: &mut OwnedVector<SO, N>) {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdVMat<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn vmat<const M: usize, const K: usize>(&self, _l: VectorView<'_, SL, K>, _r: ColumnMajorMatrix<'_, SR, K, M>, _o: &mut OwnedVector<SO, M>) {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdMapVMat<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn map_vmat<MP,MO,const M: usize, const K: usize>(&self, _l: VectorView<'_, SL, K>,
                                                                    _r: ColumnMajorMatrix<'_, SR, K, M>,
                                                                    _mapper:MP,_o: &mut OwnedVector<MO, M>) where MP: Mapper<Extent<M>,SO,MO> {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdMatMul<SL,SR,SO> for Neon {
    unsafe fn matmul<'a, const N: usize, const M: usize, const K: usize>(&self, _l: MatrixView<'_, SL, N, K>, _r: ColumnMajorMatrix<'_, SR, K, M>, _o: MatrixMutView<'a, SO, N, M>) {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdOuterProduct<SL,SR,SO> for Neon {
    #[inline(always)]
    unsafe fn outer_product<'a,const N: usize, const M: usize>(&self, _l: VectorView<'_, SL, N>,
                                                                _r: VectorView<'_, SR, M>,
                                                                _o: MatrixMutView<'a, SO, N, M>) {
        unreachable!()
    }
}

// ---------------------------------------------------------------------------
// Dummy lane-level traits and SimdResolve*Operator implementations.
// These exist so that backend-generic code whose bounds involve `SimdResolve*Operator`
// (directly or through the `ToSimd{Binary,Unary}Operator` chain in backend::common)
// still type-checks when instantiated with Neon/AutoSelect on ARM. All methods panic via
// `unreachable!()` because this backend is not yet supported (see `Neon::new`).
// The register/mask/bits types are the unit type; they can never carry real data.
// ---------------------------------------------------------------------------

/// Placeholder binary operator produced by the Neon resolve placeholders.
pub struct PlaceholderBinaryOperator<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>
}
impl<SL,SR,SO> SimdBinaryOperator<Neon,SL,SR> for PlaceholderBinaryOperator<SL,SR,SO> where SO: Copy {
    type Lhs = ();
    type Rhs = ();
    type Output = ();
    type ScalarOutput = SO;
    #[inline(always)]
    fn apply_lanes(&self,_l: Self::Lhs,_r: Self::Rhs) -> Self::Output {
        unreachable!()
    }

    #[inline(always)]
    fn apply_scalar(&self,_l: SL,_r: SR) -> SO {
        unreachable!()
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self,_f:F) -> OP where OP: SimdBinaryOperator<Neon,SL,SR> {
        unreachable!()
    }
}
/// Placeholder unary operator produced by the Neon resolve placeholders.
pub struct PlaceholderUnaryOperator<SI,SO> {
    si:PhantomData<SI>,
    so:PhantomData<SO>
}
impl<SI,SO> SimdUnaryOperator<Neon,SI> for PlaceholderUnaryOperator<SI,SO> where SO: Copy {
    type Input = ();
    type Output = ();
    type ScalarOutput = SO;
    #[inline(always)]
    fn apply_lanes(&self,_i: Self::Input) -> Self::Output {
        unreachable!()
    }

    #[inline(always)]
    fn apply_scalar(&self,_i: SI) -> SO {
        unreachable!()
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self,_f:F) -> OP where OP: SimdUnaryOperator<Neon,SI> {
        unreachable!()
    }
}
impl SimdReg<i32> for Neon {
    type Reg = ();
    type Mask = ();
    type Bits = ();
    type ShiftWidth = ();
}
impl SimdReg<i8> for Neon {
    type Reg = ();
    type Mask = ();
    type Bits = ();
    type ShiftWidth = ();
}
impl SimdShiftWidth<i32> for Neon {
    #[inline(always)]
    unsafe fn shift_width(&self,_w: usize) -> () {
        unreachable!()
    }
}
impl SimdShr<i32> for Neon {
    #[inline(always)]
    unsafe fn shr(&self,_v: (),_w: ()) -> () {
        unreachable!()
    }
}
impl SimdSplat<i32> for Neon {
    #[inline(always)]
    unsafe fn splat(&self,_v: i32) -> () {
        unreachable!()
    }
}
impl<SL,SR,SO> SimdResolveBinaryOperator<AddOperator<SL,SR,SO>,SL,SR,SO> for Neon
    where SO: Copy {
    type NativeOperator = PlaceholderBinaryOperator<SL,SR,SO>;
    #[inline(always)]
    fn resolve_operator(&self,_: &AddOperator<SL,SR,SO>) -> Self::NativeOperator {
        unreachable!()
    }
}
impl<P,SL,SR> SimdResolvePartialBinaryOperator<P,ShrOperator<P,i32>,SL,SR,i32> for Neon
    where P: ToSimdBinaryOperator<Neon> {
    type NativeOperator = PlaceholderBinaryOperator<SL,SR,i32>;
    #[inline(always)]
    fn resolve_operator(&self,_parent_operator: <P as ToSimdBinaryOperator<Self>>::NativeOperator,_operator: &ShrOperator<P,i32>) -> Self::NativeOperator {
        unreachable!()
    }
}
impl<P,SL,SR> SimdResolvePartialBinaryOperator<P,DemoteOperator<P,i8>,SL,SR,i8> for Neon
    where P: ToSimdBinaryOperator<Neon> {
    type NativeOperator = PlaceholderBinaryOperator<SL,SR,i8>;
    #[inline(always)]
    fn resolve_operator(&self,_parent_operator: <P as ToSimdBinaryOperator<Self>>::NativeOperator,_: &DemoteOperator<P,i8>) -> Self::NativeOperator {
        unreachable!()
    }
}
impl<P,SL,SR> SimdResolvePartialBinaryOperator<P,ScalarAddOperator<P,i32>,SL,SR,i32> for Neon
    where P: ToSimdBinaryOperator<Neon> {
    type NativeOperator = PlaceholderBinaryOperator<SL,SR,i32>;
    #[inline(always)]
    fn resolve_operator(&self,_parent_operator: <P as ToSimdBinaryOperator<Self>>::NativeOperator,_operator: &ScalarAddOperator<P,i32>) -> Self::NativeOperator {
        unreachable!()
    }
}
impl SimdResolveUnaryOperator<UnaryInputOperator<i32>,i32,i32> for Neon {
    type NativeOperator = PlaceholderUnaryOperator<i32,i32>;
    #[inline(always)]
    fn resolve_operator(&self,_: &UnaryInputOperator<i32>) -> Self::NativeOperator {
        unreachable!()
    }
}
impl<P,SL> SimdResolvePartialUnaryOperator<P,ShrOperator<P,i32>,SL,i32> for Neon
    where P: ToSimdUnaryOperator<Neon> {
    type NativeOperator = PlaceholderUnaryOperator<SL,i32>;
    #[inline(always)]
    fn resolve_operator(&self,_parent_operator: <P as ToSimdUnaryOperator<Self>>::NativeOperator,_operator: &ShrOperator<P,i32>) -> Self::NativeOperator {
        unreachable!()
    }
}
impl<P,SL> SimdResolvePartialUnaryOperator<P,DemoteOperator<P,i8>,SL,i8> for Neon
    where P: ToSimdUnaryOperator<Neon> {
    type NativeOperator = PlaceholderUnaryOperator<SL,i8>;
    #[inline(always)]
    fn resolve_operator(&self,_parent_operator: <P as ToSimdUnaryOperator<Self>>::NativeOperator,_: &DemoteOperator<P,i8>) -> Self::NativeOperator {
        unreachable!()
    }
}
impl<P,SL> SimdResolvePartialUnaryOperator<P,ScalarAddOperator<P,i32>,SL,i32> for Neon
    where P: ToSimdUnaryOperator<Neon> {
    type NativeOperator = PlaceholderUnaryOperator<SL,i32>;
    #[inline(always)]
    fn resolve_operator(&self,_parent_operator: <P as ToSimdUnaryOperator<Self>>::NativeOperator,_operator: &ScalarAddOperator<P,i32>) -> Self::NativeOperator {
        unreachable!()
    }
}
