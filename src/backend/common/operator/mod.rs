//! Common Backend Operator Implementation

use std::marker::PhantomData;
use std::ops::{Add, Mul, Sub};
use crate::backend::common::Backend;
use crate::traits::{NativeBackend, SimdAdd, SimdBinaryOperator, SimdMul, SimdPartialOperator, SimdReg, SimdSub};
pub mod query;

/// A type representing an operator that performs addition in the SIMD registers
pub struct SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>,
    backend: BE
}
impl<SL,SR,SO,BE> SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            sl:PhantomData,
            sr:PhantomData,
            so:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SL,SR,SO> SimdBinaryOperator<BE,SL,SR> for SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO>,
      SO: From<SL> + From<SR> + Add<SO,Output=SO> + Copy {
    type Lhs = <BE as SimdAdd<SL,SR,SO>>::Lhs;
    type Rhs = <BE as SimdAdd<SL,SR,SO>>::Rhs;
    type Output = <BE as SimdAdd<SL,SR,SO>>::Output;
    type ScalarOutput = SO;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.add(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> SO {
        SO::from(l) + SO::from(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,SL,SR> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdAdd<SL,SR,SO>,
      SO: From<SL> + From<SR> + Add<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs subtraction in the SIMD registers
pub struct SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>,
    backend: BE
}
impl<SL,SR,SO,BE> SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            sl:PhantomData,
            sr:PhantomData,
            so:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SL,SR,SO> SimdBinaryOperator<BE,SL,SR> for SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO>,
      SO: From<SL> + From<SR> + Sub<SO,Output=SO> + Copy {
    type Lhs = <BE as SimdSub<SL,SR,SO>>::Lhs;
    type Rhs = <BE as SimdSub<SL,SR,SO>>::Rhs;
    type Output = <BE as SimdSub<SL,SR,SO>>::Output;
    type ScalarOutput = SO;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.sub(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> SO {
        SO::from(l) - SO::from(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,SL,SR> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdSubOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSub<SL,SR,SO>,
      SO: From<SL> + From<SR> + Sub<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A type representing an operator that performs multiplication in the SIMD registers
pub struct SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO> {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>,
    backend: BE
}
impl<SL,SR,SO,BE> SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO> {
    #[inline(always)]
    pub fn new(backend:&BE) -> Self {
        Self {
            sl:PhantomData,
            sr:PhantomData,
            so:PhantomData,
            backend:backend.clone()
        }
    }
}
impl<BE,SL,SR,SO> SimdBinaryOperator<BE,SL,SR> for SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO>,
          <BE as SimdMul<SL,SR,SO>>::Output: Copy,
      SO: From<SL> + From<SR> + Mul<SO,Output=SO> + Copy {
    type Lhs = <BE as SimdMul<SL,SR,SO>>::Lhs;
    type Rhs = <BE as SimdMul<SL,SR,SO>>::Rhs;
    type Output = <BE as SimdMul<SL,SR,SO>>::Output;
    type ScalarOutput = SO;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe { self.backend.mul(l,r) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> SO {
        SO::from(l) * SO::from(r)
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,SL,SR> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdMulOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdMul<SL,SR,SO>,
      SO: From<SL> + From<SR> + Mul<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
