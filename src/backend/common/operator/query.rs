//! //! Common Backend Query Operator Implementation

use std::marker::PhantomData;
use std::ops::Add;
use crate::backend::common::{Backend, Regs};
use crate::traits::{Assume, NativeBackend, SimdAdd, SimdBinaryOperator, SimdDemote, SimdPartialOperator, SimdPromote, SimdReg, SimdShiftWidth, SimdShr, SimdSplat, SimdUnaryOperator};

/// A version that combines multiple operators of a type representing operators
/// that perform addition within SIMD registers
pub struct SimdQueryAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend {
    sl:PhantomData<SL>,
    sr:PhantomData<SR>,
    so:PhantomData<SO>,
    backend: BE
}
impl<SL,SR,SO,BE> SimdQueryAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend + Clone {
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
impl<BE> SimdBinaryOperator<BE,i32,i8> for SimdQueryAddOperator<i32,i8,i32,BE>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdReg<i16> +
              SimdReg<i8> +
              SimdPromote<i8,i16> +
              SimdPromote<i16,i32> +
              SimdPromote<i8,i32, Output=Regs<<BE as SimdReg<i32>>::Reg,4>> +
              SimdAdd<i32,i32,i32, Lhs=<BE as SimdReg<i32>>::Reg, Rhs=<BE as SimdReg<i32>>::Reg, Output=<BE as SimdReg<i32>>::Reg> {
    type Lhs = Regs<<BE as SimdReg<i32>>::Reg,4>;
    type Rhs = Regs<<BE as SimdReg<i8>>::Reg,1>;
    type Output = Regs<<BE as SimdReg<i32>>::Reg,4>;
    type ScalarOutput = i32;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        unsafe {
            let &[a,b,c,d] = l.as_ref();

            let regs = <BE as SimdPromote<i8,i32>>::promotion(&self.backend, r.as_ref()[0]);

            let &[ra,rb,rc,rd] = regs.as_ref();

            Regs::new([
                <BE as SimdAdd<i32,i32,i32>>::add(&self.backend, a, ra),
                <BE as SimdAdd<i32,i32,i32>>::add(&self.backend, b, rb),
                <BE as SimdAdd<i32,i32,i32>>::add(&self.backend, c, rc),
                <BE as SimdAdd<i32,i32,i32>>::add(&self.backend, d, rd),
            ])
        }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: i32, r: i8) -> i32 {
        l + r as i32
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,i32,i8> {
        f(self)
    }
}
impl<BE,SL,SR,SO> SimdPartialOperator<BE> for SimdQueryAddOperator<SL,SR,SO,BE>
    where BE: Backend + NativeBackend,
          SO: From<SL> + From<SR> + Add<SO,Output=SO> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
/// A version that combines multiple operators of a type representing right-shift operators within SIMD registers
pub struct SimdQueryShrOperator<BE,P,IO,T>
where BE: Backend + NativeBackend + SimdReg<T>,
      IO: Copy,
      T: Copy {
    backend: BE,
    parent: P,
    input_output: PhantomData<IO>,
    scalar: PhantomData<T>,
    width: <BE as SimdReg<T>>::ShiftWidth,
    sw: usize
}
impl<BE,P,IO,T> SimdQueryShrOperator<BE,P,IO,T>
    where BE: Backend + NativeBackend + SimdReg<T> + SimdShiftWidth<T> + Clone,
          IO: Copy,
          T: Copy {
    #[inline(always)]
    pub fn new(backend: &BE,parent:P,width: usize) -> Self {
        let sw = width;
        let width = unsafe { backend.shift_width(width) };

        Self {
            backend: backend.clone(),
            parent: parent,
            input_output: PhantomData::<IO>,
            scalar: PhantomData::<T>,
            width: width,
            sw: sw
        }
    }
}
impl<BE,P> SimdPartialOperator<BE> for SimdQueryShrOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,i32>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdShr<i32> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
impl<BE,P,SL,SR> SimdBinaryOperator<BE,SL,SR> for SimdQueryShrOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,i32>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdShr<i32>,
          P: SimdBinaryOperator<BE,SL,SR, Output=Regs<<BE as SimdReg<i32>>::Reg,4>, ScalarOutput=i32> {
    type Lhs = P::Lhs;
    type Rhs = P::Rhs;
    type Output = Regs<<BE as SimdReg<i32>>::Reg,4>;
    type ScalarOutput = i32;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        let i = self.parent.apply_lanes(l,r);

        let &[a,b,c,d] = i.as_ref();

        Regs::new([
            unsafe { self.backend.shr(a,self.width) },
            unsafe { self.backend.shr(b,self.width) },
            unsafe { self.backend.shr(c,self.width) },
            unsafe { self.backend.shr(d,self.width) }
        ])
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> i32 {
        let i = self.parent.apply_scalar(l,r);

        i >> self.sw
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: SimdBinaryOperator<BE, SL, SR> {
        f(self)
    }
}
impl<BE,P,SI> SimdUnaryOperator<BE,SI> for SimdQueryShrOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,i32>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdShr<i32>,
          P: SimdUnaryOperator<BE,SI,Output=Regs<<BE as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type Input = P::Input;
    type Output = Regs<<BE as SimdReg<i32>>::Reg,4>;
    type ScalarOutput = i32;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        let i = self.parent.apply_lanes(i);

        let &[a,b,c,d] = i.as_ref();

        Regs::new([
            unsafe { self.backend.shr(a,self.width) },
            unsafe { self.backend.shr(b,self.width) },
            unsafe { self.backend.shr(c,self.width) },
            unsafe { self.backend.shr(d,self.width) }
        ])
    }

    #[inline(always)]
    fn apply_scalar(&self, i: SI) -> i32 {
        let i = self.parent.apply_scalar(i);

        i >> self.sw
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: SimdUnaryOperator<BE, SI> {
        f(self)
    }
}
/// A version that combines multiple operators of a type representing scalar addition operators within SIMD registers
pub struct SimdQueryScalarAddOperator<BE,P,IO,SL,SR,SO>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO>,
          IO: Copy,
          SL: Copy,
          SR: Copy,
          SO: Copy {
    backend: BE,
    parent: P,
    input_output: PhantomData<IO>,
    sl: PhantomData<SL>,
    so: PhantomData<SO>,
    scalar: SR,
    value: <BE as SimdReg<SR>>::Reg
}
impl<BE,P,IO,SL,SR,SO> SimdQueryScalarAddOperator<BE,P,IO,SL,SR,SO>
    where BE: Backend + NativeBackend +
              SimdReg<SL> +
              SimdReg<SR> +
              SimdReg<SO> +
              SimdSplat<SR> +
              SimdAdd<SL,SR,SO> + Clone,
          IO: Copy,
          SL: Copy,
          SR: Copy,
          SO: Copy {
    #[inline(always)]
    pub fn new(backend: &BE,parent:P,value: SR) -> Self {
        let scalar = value;
        let value = unsafe { backend.splat(value) };

        Self {
            backend: backend.clone(),
            parent: parent,
            input_output: PhantomData::<IO>,
            sl: PhantomData::<SL>,
            so: PhantomData::<SO>,
            scalar: scalar,
            value: value
        }
    }
}
impl<BE,P> SimdPartialOperator<BE> for SimdQueryScalarAddOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,i32,i32,i32>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdAdd<i32,i32,i32> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP {
        f(self)
    }
}
impl<BE,P,SL,SR> SimdBinaryOperator<BE,SL,SR> for SimdQueryScalarAddOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,i32,i32,i32>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdAdd<i32,i32,i32,Lhs=<BE as SimdReg<i32>>::Reg, Rhs=<BE as SimdReg<i32>>::Reg, Output=<BE as SimdReg<i32>>::Reg>,
          P: SimdBinaryOperator<BE,SL,SR,Output=Regs<<BE as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type Lhs = P::Lhs;
    type Rhs = P::Rhs;
    type Output = Regs<<BE as SimdReg<i32>>::Reg,4>;
    type ScalarOutput = i32;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        let i = self.parent.apply_lanes(l,r);

        let &[a,b,c,d] = i.as_ref();

        unsafe {
            Regs::new([
                self.backend.add(a, self.value),
                self.backend.add(b, self.value),
                self.backend.add(c, self.value),
                self.backend.add(d, self.value)
            ])
        }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> i32 {
        let i = self.parent.apply_scalar(l,r);

        i + self.scalar
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: SimdBinaryOperator<BE, SL, SR> {
        f(self)
    }
}
impl<BE,P,SI> SimdUnaryOperator<BE,SI> for SimdQueryScalarAddOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,i32,i32,i32>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdAdd<i32,i32,i32, Lhs=<BE as SimdReg<i32>>::Reg, Rhs=<BE as SimdReg<i32>>::Reg, Output=<BE as SimdReg<i32>>::Reg>,
          P: SimdUnaryOperator<BE,SI,Output=Regs<<BE as SimdReg<i32>>::Reg,4>, ScalarOutput=i32> {
    type Input = P::Input;
    type Output = Regs<<BE as SimdReg<i32>>::Reg,4>;
    type ScalarOutput = i32;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        let i = self.parent.apply_lanes(i);

        let &[a,b,c,d] = i.as_ref();

        unsafe {
            Regs::new([
                self.backend.add(a, self.value),
                self.backend.add(b, self.value),
                self.backend.add(c, self.value),
                self.backend.add(d, self.value)
            ])
        }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: SI) -> i32 {
        let i = self.parent.apply_scalar(i);

        i + self.scalar
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: SimdUnaryOperator<BE, SI> {
        f(self)
    }
}
/// A version consisting of multiple operators combined from a type
/// that represents an operator for downcasting data types within SIMD registers
pub struct SimdQueryDemoteOperator<BE,P,I,O,SI,SO>
    where BE: Backend + NativeBackend,
          I: Copy,
          O: Copy,
          SI: Copy,
          SO: Copy {
    backend: BE,
    parent: P,
    input: PhantomData<I>,
    output: PhantomData<O>,
    si: PhantomData<SI>,
    so: PhantomData<SO>,
}
impl<BE,P,I,O,SI,SO> SimdQueryDemoteOperator<BE,P,I,O,SI,SO>
    where BE: Backend + NativeBackend + Clone,
          I: Copy,
          O: Copy,
          SI: Copy,
          SO: Copy {
    #[inline(always)]
    pub fn new(backend: &BE, parent: P) -> SimdQueryDemoteOperator<BE,P,I,O,SI,SO> {
        SimdQueryDemoteOperator {
            backend: backend.clone(),
            parent: parent,
            input: PhantomData::<I>,
            output: PhantomData::<O>,
            si: PhantomData::<SI>,
            so: PhantomData::<SO>,
        }
    }
}
impl<BE,P> SimdPartialOperator<BE>
    for SimdQueryDemoteOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>, Regs<<BE as SimdReg<i8>>::Reg,1>,i32,i8>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdReg<i8> +
              SimdDemote<i32,i8,Input=Regs<<BE as SimdReg<i32>>::Reg,4>> {
    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP {
        f(self)
    }
}
impl<BE,P,SL,SR> SimdBinaryOperator<BE,SL,SR>
    for SimdQueryDemoteOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,Regs<<BE as SimdReg<i8>>::Reg,1>,i32,i8>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdReg<i8> +
              SimdDemote<i32,i8,Input=Regs<<BE as SimdReg<i32>>::Reg,4>>,
      SL: Copy,
      SR: Copy,
      P: SimdBinaryOperator<BE,SL,SR, Output=Regs<<BE as SimdReg<i32>>::Reg,4>, ScalarOutput=i32> {
    type Lhs = P::Lhs;
    type Rhs = P::Rhs;
    type Output = Regs<<BE as SimdReg<i8>>::Reg,1>;
    type ScalarOutput = i8;

    #[inline(always)]
    fn apply_lanes(&self, l: Self::Lhs, r: Self::Rhs) -> Self::Output {
        let i = self.parent.apply_lanes(l,r);

        unsafe { Regs::new([self.backend.demotion(i)]) }
    }

    #[inline(always)]
    fn apply_scalar(&self, l: SL, r: SR) -> i8 {
        let i = self.parent.apply_scalar(l,r);

        i.assume()
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: SimdBinaryOperator<BE, SL, SR> {
        f(self)
    }
}
impl<BE,P,SI> SimdUnaryOperator<BE,SI>
    for SimdQueryDemoteOperator<BE,P,Regs<<BE as SimdReg<i32>>::Reg,4>,Regs<<BE as SimdReg<i8>>::Reg,1>,i32,i8>
    where BE: Backend + NativeBackend +
              SimdReg<i32> +
              SimdReg<i8> +
              SimdDemote<i32,i8,Input=Regs<<BE as SimdReg<i32>>::Reg,4>>,
          SI: Copy,
          P: SimdUnaryOperator<BE,SI,Output=Regs<<BE as SimdReg<i32>>::Reg,4>,ScalarOutput=i32> {
    type Input = P::Input;
    type Output = Regs<<BE as SimdReg<i8>>::Reg,1>;
    type ScalarOutput = i8;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        let i = self.parent.apply_lanes(i);

        unsafe { Regs::new([self.backend.demotion(i)]) }
    }

    #[inline(always)]
    fn apply_scalar(&self, i: SI) -> i8 {
        let i = self.parent.apply_scalar(i);

        i.assume()
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: SimdUnaryOperator<BE, SI> {
        f(self)
    }
}
/// A version consisting of multiple operators combined from a type
/// that represents an operator for downcasting data types within SIMD registers
pub struct SimdQueryUnaryInputOperator<BE,IO,S>
    where BE: Backend + NativeBackend,
          IO: Copy,
          S: Copy {
    backend: PhantomData<BE>,
    input: PhantomData<IO>,
    si: PhantomData<S>
}
impl<BE,IO,S> SimdQueryUnaryInputOperator<BE,IO,S>
    where BE: Backend + NativeBackend + Clone,
          IO: Copy,
          S: Copy {
    #[inline(always)]
    pub fn new(_backend: &BE) -> SimdQueryUnaryInputOperator<BE,IO,S> {
        SimdQueryUnaryInputOperator {
            backend: PhantomData::<BE>,
            input: PhantomData::<IO>,
            si: PhantomData::<S>
        }
    }
}
impl<BE,IO,S> SimdUnaryOperator<BE,S>
    for SimdQueryUnaryInputOperator<BE,IO,S>
    where BE: Backend + NativeBackend,
          IO: Copy,
          S: Copy {
    type Input = IO;
    type Output = IO;
    type ScalarOutput = S;

    #[inline(always)]
    fn apply_lanes(&self, i: Self::Input) -> Self::Output {
        i
    }

    #[inline(always)]
    fn apply_scalar(&self, i: S) -> S {
        i
    }

    #[inline(always)]
    fn compose<F: Fn(Self) -> OP, OP>(self, f: F) -> OP
    where OP: SimdUnaryOperator<BE, S> {
        f(self)
    }
}
