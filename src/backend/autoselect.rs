//! Automatically select the best backend for the current CPU.

use crate::backend::avx2::Avx2;
use crate::backend::common::Backend;
use crate::error::InstantiationError;
use crate::traits::{BinaryOperator, BitsBitAnd, BitsBitNot, BitsBitOr, BitsBitXor, IsScalar, NativeBackend, SimdAddAssignMatrix, SimdAddAssignVector, SimdAddVector, SimdBitAndVector, SimdBitNotVector, SimdBitOrVector, SimdBitXorVector, SimdCombinationQueryVector, SimdConvertMatrix, SimdConvertVector, SimdDemoteVector, SimdMulAssignVector, SimdMulVector, SimdPromoteVector, SimdScalarMulAssignMatrix, SimdScalarMulAssignVector, SimdScalarMulVector, SimdShlVector, SimdShrVector, SimdSubAssignVector, SimdSubVector, SimdUnaryCombinationQueryVector, ToSimdBinaryOperator, ToSimdUnaryOperator, UnaryOperator};
use crate::{MatrixMutView, MatrixView, OwnedVector, VectorMutView, VectorView};

/// The selected backend.
#[derive(Clone)]
pub enum SelectedBackend {
    Avx2(Avx2)
}
/// The auto-selected backend.
#[derive(Clone)]
pub struct AutoSelect {
    /// The selected backend.
    pub(crate) selected: SelectedBackend
}
impl Backend for AutoSelect {
    fn new() -> Result<Self, InstantiationError> {
        if is_x86_feature_detected!("avx2") {
            let backend = Avx2::new()?;

            Ok(AutoSelect {
                selected: SelectedBackend::Avx2(backend)
            })
        } else {
            Err(InstantiationError::NotSupportingError)
        }
    }
}
impl AutoSelect {
    pub fn selected_backend(&self) -> SelectedBackend {
        self.selected.clone()
    }
}
#[cfg(test)]
impl From<Avx2> for AutoSelect {
    fn from(value: Avx2) -> Self {
        AutoSelect {
            selected: SelectedBackend::Avx2(value)
        }
    }
}
impl<OP,SL,SR,SO> SimdCombinationQueryVector<OP,SL,SR,SO> for AutoSelect
    where Avx2: Backend +
                SimdCombinationQueryVector<OP,SL,SR,SO>,
          OP: BinaryOperator<Lhs=SL,Rhs=SR,Output=SO> + ToSimdBinaryOperator<Avx2>,
          SL: Copy,
          SR: Copy,
          SO: Default + Copy {
    unsafe fn combination_query_vector<'a, 'b, const N: usize>(
        &self, l: VectorView<'a, SL, N>, r: VectorView<'b, SR, N>, operator: OP
    ) -> OwnedVector<SO,N> {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.combination_query_vector(l,r,operator) }
            }
        }
    }
}
impl<OP,SI,SO> SimdUnaryCombinationQueryVector<OP,SI,SO> for AutoSelect
    where Avx2: Backend +
                SimdUnaryCombinationQueryVector<OP,SI,SO>,
          OP: UnaryOperator<Input=SI,Output=SO> + ToSimdUnaryOperator<Avx2>,
          SI: Copy,
          SO: Default + Copy {
    unsafe fn unary_combination_query_vector<'a, 'b, const N: usize>(
        &self, i: VectorView<'b, SI, N>, operator: OP
    ) -> OwnedVector<SO,N> {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.unary_combination_query_vector(i,operator) }
            }
        }
    }
}
impl<SL,SR,SO> SimdAddVector<SL,SR,SO> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdAddVector<SL,SR,SO> {
    unsafe fn add_vector<const N: usize>(&self, l: VectorView<'_, SL, N>, r: VectorView<'_, SR, N>) -> OwnedVector<SO, N> {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.add_vector(l,r) }
            }
        }
    }
}
impl<SL,SR,SO> SimdSubVector<SL,SR,SO> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdSubVector<SL,SR,SO> {
    unsafe fn sub_vector<const N: usize>(&self, l: VectorView<'_, SL, N>, r: VectorView<'_, SR, N>) -> OwnedVector<SO, N> {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.sub_vector(l,r) }
            }
        }
    }
}
impl<SL,SR,SO> SimdMulVector<SL,SR,SO> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdMulVector<SL,SR,SO> {
    unsafe fn mul_vector<const N: usize>(&self, l: VectorView<'_, SL, N>, r: VectorView<'_, SR, N>) -> OwnedVector<SO, N> {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.mul_vector(l,r) }
            }
        }
    }
}
impl<SL,SR,SO> SimdScalarMulVector<SL,SR,SO> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdScalarMulVector<SL,SR,SO> {
    unsafe fn scalarmul_vector<const N: usize>(&self, l: VectorView<'_, SL, N>, r: SR) -> OwnedVector<SO, N> {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.scalarmul_vector(l,r) }
            }
        }
    }
}
impl<SL,SR> SimdAddAssignVector<SL,SR> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdAddAssignVector<SL,SR> {
    unsafe fn add_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a, SL, N>, r: VectorView<'_, SR, N>) {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.add_assign_vector(l,r) }
            }
        }
    }
}
impl<SL,SR> SimdSubAssignVector<SL,SR> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdSubAssignVector<SL,SR> {
    unsafe fn sub_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a, SL, N>, r: VectorView<'_, SR, N>) {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.sub_assign_vector(l,r) }
            }
        }
    }
}
impl<SL,SR> SimdMulAssignVector<SL,SR> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdMulAssignVector<SL,SR> {
    unsafe fn mul_assign_vector<'a,const N: usize>(&self, l: VectorMutView<'a, SL, N>, r: VectorView<'_, SR, N>) {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.mul_assign_vector(l,r) }
            }
        }
    }
}
impl<SL,SR> SimdScalarMulAssignVector<SL,SR> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdScalarMulAssignVector<SL,SR>,
          SR: IsScalar {
    unsafe fn scalarmul_assign_vector<'a, const N: usize>(&self, l: VectorMutView<'a, SL, N>, r: SR) {
        match self.selected {
            SelectedBackend::Avx2(ref backend) => {
                unsafe { backend.scalarmul_assign_vector(l, r) }
            }
        }
    }
}
impl<T> SimdBitOrVector<T> for AutoSelect
    where Avx2: Backend + NativeBackend +
                SimdBitOrVector<T>,
          T: BitsBitOr {
    unsafe fn bitor_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: VectorView<'_, <T as BitsBitOr>::Bits, N>) -> OwnedVector<T, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.bitor_vector(l, r)
                }
            }
        }
    }
}
impl<T> SimdBitAndVector<T> for AutoSelect
    where Avx2: Backend + NativeBackend +
                SimdBitAndVector<T>,
          T: BitsBitAnd + Copy + 'static {
    unsafe fn bitand_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: VectorView<'_, <T as BitsBitAnd>::Bits, N>) -> OwnedVector<T, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.bitand_vector(l, r)
                }
            }
        }
    }
}
impl<T> SimdBitXorVector<T> for AutoSelect
    where Avx2: Backend + NativeBackend +
                SimdBitXorVector<T>,
          T: BitsBitXor {
    unsafe fn bitxor_vector<const N: usize>(&self, l: VectorView<'_, T, N>, r: VectorView<'_, <T as BitsBitXor>::Bits, N>) -> OwnedVector<T, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.bitxor_vector(l, r)
                }
            }
        }
    }
}
impl<T> SimdBitNotVector<T> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdBitNotVector<T>,
          T: BitsBitNot {
    unsafe fn bitnot_vector<const N: usize>(&self, l: VectorView<'_, T, N>) -> OwnedVector<T, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.bitnot_vector(l)
                }
            }
        }
    }
}
impl<T> SimdShlVector<T> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdShlVector<T> {
    unsafe fn shl_vector<const N: usize>(&self, l: VectorView<'_, T, N>, width: usize) -> OwnedVector<T, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.shl_vector(l,width)
                }
            }
        }
    }
}
impl<T> SimdShrVector<T> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdShrVector<T> {
    unsafe fn shr_vector<const N: usize>(&self, l: VectorView<'_, T, N>, width: usize) -> OwnedVector<T, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.shr_vector(l,width)
                }
            }
        }
    }
}
impl<SS,SD> SimdPromoteVector<SS,SD> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdPromoteVector<SS,SD> {
    unsafe fn promotion_vector<'a, const N: usize>(&self, s: VectorView<'a, SS, N>) -> OwnedVector<SD, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.promotion_vector(s)
                }
            }
        }
    }
}
impl<SS,SD> SimdDemoteVector<SS,SD> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdDemoteVector<SS,SD> {
    unsafe fn demotion_vector<'a, const N: usize>(&self, s: VectorView<'a, SS, N>) -> OwnedVector<SD, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.demotion_vector(s)
                }
            }
        }
    }
}
impl<SS,SD> SimdConvertVector<SS,SD> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdConvertVector<SS,SD> {
    unsafe fn convert_vector<'a, const N: usize>(&self, s: VectorView<'a, SS, N>) -> OwnedVector<SD, N> {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.convert_vector(s)
                }
            }
        }
    }
}
impl<SL,SR> SimdScalarMulAssignMatrix<SL,SR> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdScalarMulAssignMatrix<SL,SR> {
    unsafe fn scalar_mul_assign_matrix<'a, const N: usize, const M: usize>(&self, l: MatrixMutView<'a, SL, N, M>, r: SR) {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.scalar_mul_assign_matrix(l, r)
                }
            }
        }
    }
}
impl<SL,SR> SimdAddAssignMatrix<SL,SR> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdAddAssignMatrix<SL,SR> {
    unsafe fn add_assign_matrix<'a, const N: usize, const M: usize>(&self, l: MatrixMutView<'a, SL, N, M>, r: MatrixView<'_, SR, N, M>) {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.add_assign_matrix(l, r)
                }
            }
        }
    }
}
impl<SS,SD> SimdConvertMatrix<SS,SD> for AutoSelect
    where Avx2: Backend + NativeBackend + SimdConvertMatrix<SS,SD> {
    unsafe fn convert_matrix<'a, const N: usize, const M: usize>(&self, s: MatrixView<'_, SS, N, M>, acc: MatrixMutView<'a, SD, N, M>) {
        unsafe {
            match self.selected {
                SelectedBackend::Avx2(ref backend) => {
                    backend.convert_matrix(s,acc)
                }
            }
        }
    }
}
