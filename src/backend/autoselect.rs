//! Automatically select the best backend for the current CPU.

use crate::backend::avx2::Avx2;
use crate::backend::common::Backend;
use crate::error::InstantiationError;
use crate::traits::{BinaryOperator, IsScalar, NativeBackend, SimdCombinationQueryVector, SimdMulAssignVector, SimdMulVector, SimdScalarMulAssignVector, SimdScalarMulVector, SimdUnaryCombinationQueryVector, ToSimdBinaryOperator, ToSimdUnaryOperator, UnaryOperator};
use crate::{OwnedVector, VectorMutView, VectorView};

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