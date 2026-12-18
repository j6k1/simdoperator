//! Trait and data type features for abstracting SIMD operations

use std::fmt::Debug;
use std::mem::MaybeUninit;
use crate::{ColumnMajorMatrix, MatrixMutView, MatrixView, OwnedVector, VectorMutView, VectorView};
use crate::backend::common::{Backend, Extent};
use crate::traits::private::BindBackendBase;

/// Addition at the SIMD register level
pub trait SimdAdd<SL,SR,SO>: SimdReg<SL> + SimdReg<SR> + SimdReg<SO> {
    /// Register Type on the Left-Hand Side
    type Lhs: Copy;
    /// Register Type on the Right-Hand Side
    type Rhs: Copy;
    /// Type of the Output SIMD Register
    type Output: Copy;
    ///
    /// # Arguments
    /// * `l` - Left hand side of the addition
    /// * `r` - Right hand side of the addition
    unsafe fn add(&self,l:Self::Lhs,r:Self::Rhs) -> Self::Output;
}
/// Subtract at the SIMD register level
pub trait SimdSub<SL,SR,SO>: SimdReg<SL> + SimdReg<SR> + SimdReg<SO> {
    /// Register Type on the Left-Hand Side
    type Lhs: Copy;
    /// Register Type on the Right-Hand Side
    type Rhs: Copy;
    /// Type of the Output SIMD Register
    type Output: Copy;
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Subtraction
    /// * `r` - Right hand side of the Subtraction
    unsafe fn sub(&self,l:Self::Lhs,r:Self::Rhs) -> Self::Output;
}
/// Multiply at the SIMD register level
pub trait SimdMul<SL,SR,SO>: SimdReg<SL> + SimdReg<SR> + SimdReg<SO> + SimdAdd<SO,SO,SO> + Sized {
    /// Register Type on the Left-Hand Side
    type Lhs: Copy;
    /// Register Type on the Right-Hand Side
    type Rhs: Copy;
    type Output: FoldRegs<SO,Self>;
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Multiply
    /// * `r` - Right hand side of the Multiply
    unsafe fn mul(&self,l:<Self as SimdMul<SL,SR,SO>>::Lhs,r:<Self as SimdMul<SL,SR,SO>>::Rhs) -> <Self as SimdMul<SL,SR,SO>>::Output;
}
/// Multiply a scalar by a SIMD register
pub trait SimdScalarMul<SL,SR,SO>: SimdReg<SL> + SimdReg<SR> + SimdReg<SO> + SimdMul<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Multiply
    /// * `r` - Right hand side of the Multiply
    unsafe fn scalarmul(&self,l:SL,r:<Self as SimdReg<SR>>::Reg) -> <Self as SimdMul<SL,SR,SO>>::Output;
}
/// Apply the sign to each element of the register
pub trait SimdSign<S>: SimdReg<S>
    where S: BitsBitXor,
          Self: SimdReg<<S as BitsBitXor>::Bits> + SimdBitXor<S> {
    /// Input type of the sign operation
    type Input: Copy;
    /// Output type of the sign operation
    type Output: Copy;
    /// # Arguments
    /// * `l` - Left hand side of the sign operation
    /// * `mask` - Sign mask
    fn sign(&self,l:Self::Input,mask:<Self as SimdReg<<S as BitsBitXor>::Bits>>::Reg) -> Self::Output;
}
/// Bitwise OR at the SIMD register level
pub trait SimdBitOr<S>: SimdReg<S>
    where S: BitsBitOr,
          Self: SimdReg<<S as BitsBitOr>::Bits> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise OR
    /// * `r` - Right hand side of the Bitwise OR
    unsafe fn bitor(&self,l:<Self as SimdReg<S>>::Reg,r:<Self as SimdReg<<S as BitsBitOr>::Bits>>::Reg) -> <Self as SimdReg<S>>::Reg;
}
/// Bitwise AND at the SIMD register level
pub  trait SimdBitAnd<S>: SimdReg<S>
    where S: BitsBitAnd,
          Self: SimdReg<<S as BitsBitAnd>::Bits>{
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise AND
    /// * `r` - Right hand side of the Bitwise AND
    unsafe fn bitand(&self,l:<Self as SimdReg<S>>::Reg,r:<Self as SimdReg<<S as BitsBitAnd>::Bits>>::Reg) -> <Self as SimdReg<S>>::Reg;
}
/// Bitwise XOR at the SIMD register level
pub trait SimdBitXor<S>: SimdReg<S>
    where S: BitsBitXor,
          Self: SimdReg<<S as BitsBitXor>::Bits> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise XOR
    /// * `r` - Right hand side of the Bitwise XOR
    unsafe fn bitxor(&self,l:<Self as SimdReg<S>>::Reg,r:<Self as SimdReg<<S as BitsBitXor>::Bits>>::Reg) -> <Self as SimdReg<S>>::Reg;
}
/// Bitwise NOT at the SIMD register level
pub trait SimdBitNot<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `v` - A register that stores a bit not
    unsafe fn bitnot(&self,v:Self::Reg) -> Self::Reg;
}
/// Generate register values for the shift width of each element of the SIMD register
pub trait SimdShiftWidth<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `w` - Scalar value of the shift width
    unsafe fn shift_width(&self,w:usize) -> Self::ShiftWidth;
}
/// Generate register values for bits left shift of each element of the SIMD register
pub trait SimdShl<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `w` - shift width
    unsafe fn shl(&self,v:Self::Reg,w:<Self as SimdReg<S>>::ShiftWidth) -> Self::Reg;
}
/// Generate register values for bits right shift of each element of the SIMD register
pub trait SimdShr<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `w` - shift width
    unsafe fn shr(&self,v:Self::Reg,w:<Self as SimdReg<S>>::ShiftWidth) -> Self::Reg;
}
/// Generate register values for splatting a scalar value into a SIMD register
pub trait SimdSplat<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `v` - A scalar value that will be splatted into a SIMD register
    unsafe fn splat(&self,v:S) -> Self::Reg;
}
/// A trait that represents binary operators
pub trait SimdBinaryOperator<BE,SL,SR>
    where BE: Backend + NativeBackend,
          Self: Sized {
    type Lhs: Copy;
    type Rhs: Copy;
    type Output: Copy;
    type ScalarOutput: Copy;

    fn apply_lanes(&self, l:Self::Lhs, r:Self::Rhs) -> Self::Output;
    fn apply_scalar(&self,l:SL,r:SR) -> Self::ScalarOutput;
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdBinaryOperator<BE,SL,SR>;
}
/// A trait that represents unary operators
pub trait SimdUnaryOperator<BE,SI>
    where BE: Backend + NativeBackend,
          Self: Sized {
    type Input: Copy;
    type Output: Copy;
    type ScalarOutput: Copy;

    fn apply_lanes(&self, i:Self::Input) -> Self::Output;
    fn apply_scalar(&self,i:SI) -> Self::ScalarOutput;
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdUnaryOperator<BE,SI>;
}
/// A trait that represents a subset of operators used in combination
pub trait SimdPartialOperator<BE> where Self: Sized {
    fn compose<F: Fn(Self) -> OP,OP>(self, f: F) -> OP where OP: SimdPartialOperator<BE>;
}
/// A trait that converts operators in the abstract layer into operator types associated with specific backends
pub trait SimdResolvePartialBinaryOperator<P,OP,SL,SR,SO>
    where Self: Backend + NativeBackend,
          P: ToSimdBinaryOperator<Self> {
    type NativeOperator: SimdBinaryOperator<Self,SL,SR,ScalarOutput=SO>;
    fn resolve_operator(&self,parent_operator:<P as ToSimdBinaryOperator<Self>>::NativeOperator,operator:&OP) -> Self::NativeOperator;
}
/// A feature that converts binary operators in the abstract layer to operator types associated with specific backends
pub trait SimdResolveBinaryOperator<OP,SL,SR,SO>
    where Self: Backend + NativeBackend {
    type NativeOperator: SimdBinaryOperator<Self,SL,SR,ScalarOutput=SO>;
    fn resolve_operator(&self,operator:&OP) -> Self::NativeOperator;
}
/// A property that converts unary operators in the abstract layer to operator types associated with a specific backend
pub trait SimdResolvePartialUnaryOperator<P,OP,SI,SO>
    where Self: Backend + NativeBackend,
          P: ToSimdUnaryOperator<Self> {
    type NativeOperator: SimdUnaryOperator<Self,SI,ScalarOutput=SO>;
    fn resolve_operator(&self,parent_operator:<P as ToSimdUnaryOperator<Self>>::NativeOperator,operator:&OP) -> Self::NativeOperator;
}
/// A feature that converts unary operators within the abstraction layer into operator types associated
/// with specific backends
pub trait SimdResolveUnaryOperator<OP,SI,SO>
    where Self: Backend + NativeBackend {
    type NativeOperator: SimdUnaryOperator<Self,SI,ScalarOutput=SO>;
    fn resolve_operator(&self,operator:&OP) -> Self::NativeOperator;
}
/// The trait to apply operators to vectors
pub trait SimdQueryVector<SL,SR,SO,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r` - Right hand side
    unsafe fn query_vector<'a,'b,const N: usize>(&self, l:VectorView<'a,SL,N>, r:VectorView<'b,SR,N>,operator:&OP) -> OwnedVector<SO,N>;
}
/// A trait that applies operators to vectors in-place
pub trait SimdQueryAssignVector<SL,SR,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r` - Right hand side
    unsafe fn query_assign_vector<'a,const N: usize>(&self, l:VectorMutView<'a,SL,N>, r:VectorView<'_,SR,N>,operator:&OP);
}
/// A trait that applies operators to vectors along with scalar values
pub trait SimdScalarQueryVector<SL,SR,SO,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    unsafe fn scalar_query_vector<const N: usize>(&self, l:VectorView<'_,SL,N>, operator:&OP) -> OwnedVector<SO,N>;
}
/// A trait to write the results of applying operators
/// to vectors and scalar values to the specified buffer
pub trait SimdScalarQueryVectorInto<SL,SR,SO,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    unsafe fn scalar_query_vector_into<'a,const N: usize>(&self, l:&VectorView<'_,SL,N>, acc:VectorMutView<'a,SO,N>,operator:&OP);
}
/// A trait that applies operators to vectors along with scalar values in-place
pub trait SimdScalarQueryAssignVector<SL,SR,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    unsafe fn scalar_query_assign_vector<'a,const N: usize>(&self, l:VectorMutView<'a,SL,N>, operator:&OP);
}
/// A trait that applies operators to matrix in-place
pub  trait SimdQueryAssignMatrix<SL,SR,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r` - Right hand side
    unsafe fn query_assign_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixMutView<'a,SL,N,M>, r: MatrixView<'_,SR,N,M>, operator:&OP);
}
/// A trait that applies operators to matrix along with scalar values
pub trait SimdScalarQueryMatrix<SL,SR,SO,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    unsafe fn scalar_query_matrix<'a,const N: usize,const M: usize>(&self, l:MatrixView<'_,SL,N,M>, operator:&OP, acc: MatrixMutView<'a,SO,N,M>);
}
/// A trait that applies operators to matrix along with scalar values in-place
pub trait SimdScalarQueryAssignMatrix<SL,SR,OP,K> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    unsafe fn scalar_query_assign_matrix<'a,const N: usize,const M: usize>(&self, l:MatrixMutView<'a,SL,N,M>, operator:&OP);
}
/// The property whereby operations that do not require the value
/// on the right-hand side are applied to each component of a vector
pub trait SimdUnaryQueryVector<SI,SO,OP,K> {
    ///
    /// # Arguments
    /// * `i` - input vector
    unsafe fn unary_query_vector<const N: usize>(&self, i:VectorView<'_,SI,N>, operator:&OP) -> OwnedVector<SO,N>;
}
/// The property whereby operations that do not require the value
/// on the right-hand side are applied to each component of a matrix
pub trait SimdUnaryQueryMatrix<SS,SD,OP,K> {
    ///
    /// # Arguments
    /// * `s` - Matrix to convert the data types of each element of
    unsafe fn unary_query_matrix<'a,const N: usize,const M: usize>(&self, s:MatrixView<'_,SS,N,M>, acc:MatrixMutView<'a,SD,N,M>, operator:&OP);
}
/// The property of applying bitwise operations to vectors
pub trait SimdBitOpQueryVector<T,OP> where Self: SimdReg<T> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r - Right hand side
    unsafe fn bitop_query_vector<const N: usize>(&self, l: VectorView<'_,T,N>, r: VectorView<'_,<Self as SimdReg<T>>::Bits,N>, operator:&OP) -> OwnedVector<T,N>;
}
/// The trait of applying operators to vectors loaded with LoadSeqThe trait of applying operators to vectors loaded with LoadSeq
pub trait SimdQueryVectorLoadSeq<SL,SR,SO,OP> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r` - Right hand side
    unsafe fn query_vector_load_seq<'a,'b,const N: usize>(&self, l:VectorView<'a,SL,N>, r:VectorView<'b,SR,N>,operator:&OP) -> OwnedVector<SO,N>;
}
/// The trait to apply operators to loaded vectors and write the results using the StoreSeq implementation
pub trait SimdQueryVectorStoreSeq<SL,SR,SO,OP> {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r` - Right hand side
    unsafe fn query_vector_store_seq<'a,'b,const N: usize>(&self, l:VectorView<'a,SL,N>, r:VectorView<'b,SR,N>,operator:&OP) -> OwnedVector<SO,N>;
}
/// The trait to apply combination operators to vectors
pub trait SimdCombinationQueryVector<OP,SL,SR,SO>
    where Self: Backend {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r` - Right hand side
    unsafe fn combination_query_vector<'a,'b,const N: usize>(
        &self, l:VectorView<'a,SL,N>, r:VectorView<'b,SR,N>,operator:OP
    ) -> OwnedVector<SO,N>;
}
/// The trait to apply combination unary operators to vectors
pub trait SimdUnaryCombinationQueryVector<OP,SI,SO>
    where Self: Backend {
    ///
    /// # Arguments
    /// * `l` - Left hand side
    /// * `r` - Right hand side
    unsafe fn unary_combination_query_vector<'a,const N: usize>(
        &self, i:VectorView<'a,SI,N>, operator:OP
    ) -> OwnedVector<SO,N>;
}
/// Apply AddAssign to each element of a Vector
/// Apply AddAssign to each element of a Vector
pub trait SimdAddAssignVector<SL,SR> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the AddAssign
    /// * `r` - Right hand side of the AddAssign`
    unsafe fn add_assign_vector<'a,const N: usize>(&self, l:VectorMutView<'a,SL,N>, r:VectorView<'_,SR,N>);
}
/// Apply Add to each element of a Vector
pub trait SimdAddVector<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Add
    /// * `r` - Right hand side of the Add
    unsafe fn add_vector<'a,'b,const N: usize>(&self, l:VectorView<'a,SL,N>, r:VectorView<'b,SR,N>) -> OwnedVector<SO,N>;
}
/// Apply SubAssign to each element of a Vector
pub trait SimdSubAssignVector<SL,SR> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the SubAssign
    /// * `r` - Right hand side of the SubAssign
    unsafe fn sub_assign_vector<'a,const N: usize>(&self, l:VectorMutView<'a,SL,N>, r:VectorView<'_,SR,N>);
}
/// Apply Sub to each element of a Vector
pub trait SimdSubVector<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Sub
    /// * `r` - Right hand side of the Sub
    unsafe fn sub_vector<'a,'b,const N: usize>(&self, l:VectorView<'a,SL,N>, r:VectorView<'b,SR,N>) -> OwnedVector<SO,N>;
}
/// Apply MulAssign to each element of a Vector
pub trait SimdMulAssignVector<SL,SR> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the MulAssign
    /// * `r` - Right hand side of the MulAssign
    unsafe fn mul_assign_vector<'a,const N: usize>(&self, l:VectorMutView<'a,SL,N>, r:VectorView<'_,SR,N>);
}
/// Apply Mul to each element of a Vector
pub trait SimdMulVector<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Mul
    /// * `r` - Right hand side of the Mul
    unsafe fn mul_vector<const N: usize>(&self, l:VectorView<'_,SL,N>, r:VectorView<'_,SR,N>) -> OwnedVector<SO,N>;
}
/// Multiply each element of the vector by a scalar value to update its value
pub trait SimdScalarMulAssignVector<SL,SR> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Mul
    /// * `r` - Right hand side of the Mul
    unsafe fn scalarmul_assign_vector<'a,const N: usize>(&self, l:VectorMutView<'a,SL,N>, r: SR);
}
/// Multiply each element of the vector by a scalar value
pub trait SimdScalarMulVector<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Mul
    /// * `r` - Right hand side of the Mul
    unsafe fn scalarmul_vector<const N: usize>(&self, l:VectorView<'_,SL,N>, r: SR) -> OwnedVector<SO,N>;
}
pub trait SimdScalarMulVectorInto<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Mul
    /// * `r` - Right hand side of the Mul
    unsafe fn scalarmul_vector_into<'a, const N: usize>(&self, l: &VectorView<'_, SL, N>, r: SR, o: VectorMutView<'a, SO, N>);
}
/// Apply a bitwise XOR to each element of a Vector
pub trait SimdScalarBitXorVector<S>
    where S: BitsBitXor {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise XOR
    /// * `r` - Right hand side of the Bitwise XOR
    unsafe fn scalar_bitxor_vector<const N: usize>(&self, l:VectorView<'_,S,N>, r: <S as BitsBitXor>::Bits) -> OwnedVector<S,N>;
}
/// Apply a bitwise AND to each element of a Vector
pub trait SimdScalarBitAndVector<S>
    where S: BitsBitAnd {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise AND
    /// * `r` - Right hand side of the Bitwise AND
    unsafe fn scalar_bitand_vector<const N: usize>(&self, l:VectorView<'_,S,N>, r: <S as BitsBitAnd>::Bits) -> OwnedVector<S,N>;
}
/// Apply a bitwise OR to each element of a Vector
pub trait SimdScalarBitOrVector<S>
    where S: BitsBitOr {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise OR
    /// * `r` - Right hand side of the Bitwise OR
    unsafe fn scalar_bitor_vector<const N: usize>(&self, l:VectorView<'_,S,N>, r: <S as BitsBitOr>::Bits) -> OwnedVector<S,N>;
}
/// Apply a bitwise XOR operation to each element of each vector
pub trait SimdBitXorVector<S>
    where S: BitsBitXor {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise XOR
    /// * `r` - Right hand side of the Bitwise XOR
    unsafe fn bitxor_vector<const N: usize>(&self, l:VectorView<'_,S,N>, r: VectorView<'_,<S as BitsBitXor>::Bits,N>)
        -> OwnedVector<S,N>;
}
/// Apply a bitwise AND operation to each element of each vector
pub trait SimdBitAndVector<S>
    where S: BitsBitAnd {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise AND
    /// * `r` - Right hand side of the Bitwise AND
    unsafe fn bitand_vector<const N: usize>(&self, l:VectorView<'_,S,N>, r: VectorView<'_,<S as BitsBitAnd>::Bits,N>)
        -> OwnedVector<S,N>;
}
/// Apply a bitwise OR operation to each element of each vector
pub trait SimdBitOrVector<S>
    where S: BitsBitOr {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Bitwise OR
    /// * `r` - Right hand side of the Bitwise OR
    unsafe fn bitor_vector<const N: usize>(&self, l:VectorView<'_,S,N>, r: VectorView<'_,<S as BitsBitOr>::Bits,N>)
        -> OwnedVector<S,N>;
}
/// Apply a bitwise Bit Not to each element of a Vector
pub trait SimdBitNotVector<S> {
    ///
    /// # Arguments
    /// * `v` - Vector to apply Bit Not to
    unsafe fn bitnot_vector<const N: usize>(&self, v:VectorView<'_,S,N>) -> OwnedVector<S,N>;
}
/// Apply a bitwise Left Shift to each element of a Vector
pub trait SimdShlVector<S> {
    ///
    /// # Arguments
    /// * `v` - Vector to apply Left Shift to
    /// * `w` - Number of bits to shift by
    unsafe fn shl_vector<const N: usize>(&self, v:VectorView<'_,S,N>, w:usize) -> OwnedVector<S,N>;
}
/// Apply a bitwise Right Shift to each element of a Vector
pub trait SimdShrVector<S> {
    ///
    /// # Arguments
    /// * `v` - Vector to apply Right Shift to
    /// * `w` - Number of bits to shift by
    unsafe fn shr_vector<const N: usize>(&self, v:VectorView<'_,S,N>, w:usize) -> OwnedVector<S,N>;
}
/// Apply a bitwise Add Assign to each element of a Matrix
pub trait SimdAddAssignMatrix<SL,SR> {
    ///
    /// # Arguments
    /// * `l` - Left hand side of the Add Assign
    /// * `r` - Right hand side of the Add Assign
    unsafe fn add_assign_matrix<'a,const N: usize,const M: usize>(&self, l:MatrixMutView<'a,SL,N,M>, r:MatrixView<'_,SR,N,M>);
}
/// Update each element of the Matrix with the result of multiplying it by a scalar value
pub trait SimdScalarMulAssignMatrix<SL,SR> {
    ///
    /// # Arguments
    /// * `l` - Scalar value to multiply each element of the Matrix by
    /// * `r` - Matrix to multiply each element of by the scalar value
    unsafe fn scalar_mul_assign_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixMutView<'a,SL,N,M>, r: SR);
}
/// Writes the result of multiplying each element of the array by a scalar value to the argument `acc`
pub trait SimdScalarMulMatrix<SL,SR,SO> {
    type OutputScalar: Default + Copy;
    ///
    /// # Arguments
    /// * `l` - Scalar value to multiply each element of the Matrix by
    /// * `r` - Matrix to multiply each element of by the scalar value
    /// * `acc` - Matrix to write the result of the multiplication to
    unsafe fn scalar_mul_matrix<'a,const N: usize,const M: usize>(&self, l: MatrixView<'_,SL,N,M>, r: SR, acc: MatrixMutView<'a,SO,N,M>);
}
/// Converting the data types of each element in a matrix
pub trait SimdConvertMatrix<SS,SD> {
    ///
    /// # Arguments
    /// * `s` - Matrix to convert the data types of each element of
    unsafe fn convert_matrix<'a,const N: usize,const M: usize>(&self, s:MatrixView<'_,SS,N,M>, acc:MatrixMutView<'a,SD,N,M>);
}
/// Calculating the dot product of two vectors kernel
pub trait SimdDotKernel<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    unsafe fn dot<'a,'b,const N: usize,const COLS:usize>(&self,l:&VectorView<'a,SL,N>,r:VectorView<'b,SR,N>) -> SO;
}
/// Calculating the dot product of two vectors
pub trait SimdDot<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    unsafe fn dot<'a,'b,const N: usize>(&self,l:&VectorView<'a,SL,N>,r:VectorView<'b,SR,N>) -> SO;
}
/// Calculate the cross product of two vectors
pub trait SimdOuterProduct<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `o` - Output matrix
    unsafe fn outer_product<'a,const N: usize,const M: usize>(&self,l:VectorView<'a,SL,N>,
                                                       r:VectorView<'a,SR,M>,
                                                       o:MatrixMutView<'a,SO,N,M>);
}
/// Vector * Matrix Product
pub trait SimdVMat<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `o` - Output vector
    unsafe fn vmat<'a,'b,const M: usize,const K: usize>(&self,
                                              l:VectorView<'a,SL,K>,
                                              r:ColumnMajorMatrix<'b,SR,K,M>,
                                              o:&mut OwnedVector<SO,M>);
}
/// Map onto the product of Vectors * Matrix
pub trait SimdMapVMat<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `o` - Output vector
    unsafe fn map_vmat<'a,'b,MP,MO,const M: usize,const K: usize>(&self,
                                                        l:VectorView<'a,SL,K>,
                                                        r:ColumnMajorMatrix<'b,SR,K,M>,
                                                        mapper:MP,
                                                        o:&mut OwnedVector<MO,M>) where MP: Mapper<Extent<M>,SO,MO>;
}
/// Matrix * Vector Product
pub trait SimdMatVec<SL,SR,SO> {
    ///
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `o` - Output vector
    unsafe fn matvec<'a,const N: usize,const K: usize>(&self,
                                                l:MatrixView<'a,SL,N,K>,
                                                r:VectorView<'a,SR,K>,
                                                o:&mut OwnedVector<SO,N>);
}
/// Matrix * Matrix Product kernel
pub trait SimdMatMulKernel<SL,SR,SO> {
    /// Matrix * Matrix Product kernel
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `o` - Output matrix
    unsafe fn matmul<'a,const N: usize,const M: usize,const K: usize,const ROWS: usize,const COLS: usize>(
        &self,
        l:MatrixView<'a,SL,N,K>,
        r:ColumnMajorMatrix<'a,SR,K,M>,
        o:MatrixMutView<'a,SO,N,M>);
    /// Product of Submatrices by Tiles
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `i` - Tile index
    /// * `j` - Tile index
    /// * `acc` - Output matrix
    unsafe fn matmul_tile<'a,const N: usize,const M: usize,const K: usize,const ROWS: usize,const COLS: usize>(
        &self,
        l:&MatrixView<'a,SL,N,K>,
        r:&ColumnMajorMatrix<'a,SR,K,M>,
        rows:usize,
        cols:usize,
        i:usize,
        j:usize,
        acc:&mut MatrixMutView<'a,SO,N,M>
    );
}
/// Matrix * Matrix Product
pub trait SimdMatMul<SL,SR,SO> {
    /// Matrix * Matrix Product
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `o` - Output matrix
    unsafe fn matmul<'a,const N: usize,const M: usize,const K: usize>(&self,
                                                               l:MatrixView<'a,SL,N,K>,
                                                               r:ColumnMajorMatrix<'a,SR,K,M>,
                                                               o:MatrixMutView<'a,SO,N,M>);
}
/// LinearCombination
pub trait SimdLinearCombination<SL,SR,C> {
    /// LinearCombination
    /// # Arguments
    /// * `lines` - Lines to combine
    /// * `acc` - Accumulator
    unsafe fn linear_combination<'a,'b,const N: usize>(&self,
                                                       acc: VectorMutView<'b,SL,N>,
                                                       lines: &'a [(VectorView<'a,SR,N>,C)]
    );
}
/// LinearCombinationKernel
pub trait SimdLinearCombinationKernel<SL,SR,C,K> {
    /// LinearCombination kernel
    /// # Arguments
    /// * `lines` - Lines to combine
    /// * `acc` - Accumulator
    unsafe fn linear_combination<'a,'b,const N: usize>(&self,
                                                       acc: VectorMutView<'b,SL,N>,
                                                       lines: &'a [(VectorView<'a,SR,N>,C)]
    );
}
/// Sums each element in the SIMD register as a single scalar value and returns the result
pub trait SimdHSum<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `v` - SIMD register
    unsafe fn hsum(&self,v:Self::Reg) -> S;
}
/// Max each element in the SIMD register as a single scalar value and returns the result
pub trait SimdHMax<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `v` - SIMD register
    fn hmax(&self,v:Self::Reg) -> S;
}
/// Min each element in the SIMD register as a single scalar value and returns the result
pub trait SimdHMin<S>: SimdReg<S> {
    ///
    /// # Arguments
    /// * `v` - SIMD register
    fn hmin(&self,v:Self::Reg) -> S;
}
/// Transpose the elements in a register within a group of registers and return them
pub trait SimdTranspose<S,const ROWS: usize> where Self: SimdReg<S> {
    /// # Arguments
    /// * `v` - SIMD registers
    unsafe fn transpose<'a,const N: usize,const M: usize>(v:[Self::Reg; ROWS]) -> [Self::Reg; ROWS];
}
/// Define the number of lanes in SIMD for each type
pub trait SimdLanes<S> {
    const LANES: usize;
}
/// For each type, this defines the value of `Rows` when performing parallel computations by rows or columns.
pub trait SimdRows<S> {
    const ROWS: usize;
}
/// For each type, this defines the value of `Cols` when performing parallel computations by rows or columns.
pub trait SimdCols<S> {
    const COLS: usize;
}
/// A trait that defines the SIMD register type for each type
pub trait SimdReg<S> {
    /// The type of the SIMD register
    type Reg: Copy;
    /// The type of the SIMD mask
    type Mask: Copy;
    /// The type of the bit sequence corresponding to `S`The type of the bit sequence corresponding to `S`
    type Bits: Copy;
    /// Register type representing the shift width
    type ShiftWidth: Copy;
}
/// Load a value from memory into a SIMD register
pub trait SimdLoad<S>: SimdReg<S> {
    /// # Arguments
    /// * `ptr`: Pointer to the memory location to load from
    unsafe fn load(&self,ptr: *const S) -> Self::Reg;
}
/// Store a value from a SIMD register into memory
pub trait SimdStore<S>: SimdReg<S> {
    /// # Arguments
    /// * `ptr`: Pointer to the memory location to store to
    /// * `reg`: Value to store
    unsafe fn store(&self, ptr: *mut S, reg: Self::Reg);
}
/// Load a value from aligned memory into a SIMD register
pub trait SimdLoadAligned<S>: SimdReg<S> {
    /// # Arguments
    /// * `ptr`: Pointer to the memory location to load from
    unsafe fn load_aligned(&self,ptr: *const S) -> Self::Reg;
}
/// Store the values of the SIMD registers in aligned memory
pub trait SimdStoreAligned<S>: SimdReg<S> {
    /// # Arguments
    /// * `ptr`: Pointer to the memory location to store to
    /// * `reg`: Value to store
    unsafe fn store_aligned(&self, ptr: *mut S, reg: Self::Reg);
}
/// Load a value from memory into a multi-element SIMD register
pub trait SimdLoadSeq<S,R>
    where R: Copy {
    /// # Arguments
    /// * `ptr`: Pointer to the memory location to load from
    unsafe fn load_seq(&self, ptr: *const S) -> R;
}
/// Storing a multi-element register in memory
pub trait SimdStoreSeq<S,R>
    where R: Copy {
    /// # Arguments
    /// * `ptr` - Pointer to the memory location to store to
    /// * `reg` - Value to store
    unsafe fn store_seq(&self, ptr: *mut S, reg: R);
}
/// Load values from memory into SIMD registers in parts
pub trait SimdPartialLoad<S>: SimdReg<S> {
    /// # Arguments
    /// * `ptr`: Pointer to the memory location to load from
    unsafe fn partial_load(&self,input: &[S], rem: usize) -> Self::Reg;
}
/// Store part of the SIMD register values in memory
pub trait SimdPartialStore<S>: SimdReg<S> {
    /// # Arguments
    /// * `ptr`: Pointer to the memory location to store to
    /// * `reg`: Value to store
    unsafe fn partial_store(&self, output: &mut [S], reg: Self::Reg, rem: usize);
}
/// A trait that returns an aligned temporary area used in partial load/store implementations
pub trait SimdRegBuf {
    /// Temporary buffer
    type Buffer: AsRef<[MaybeUninit<u8>]> + AsMut<[MaybeUninit<u8>]>;
    /// Returns uninitialized memory
    unsafe fn uninit() -> Self::Buffer;
    /// Returns initialized memory
    unsafe fn initialized<T>(input: &[T], rem: usize) -> Self::Buffer;
}
/// Read values from memory that are smaller than the size of the multi-element SIMD register
/// to which they are to be loaded, and store them in the multi-element SIMD register.
pub trait SimdPartialLoadSeq<S,R>
    where R: Copy {
    /// # Arguments
    /// * `input`: A slice starting at the memory location being read
    unsafe fn partial_load_seq<const N: usize>(&self, input: &[S]) -> R;
}
///Writes a multi-element register that is larger than the size of the target memory range to that memory range.
pub trait SimdPartialStoreSeq<S,R>
    where R: Copy {
    /// # Arguments
    /// * `output` - A mutable slice starting at the memory location being written to
    /// * `reg` - Value to store
    unsafe fn partial_store_seq<const N: usize>(&self, output: &mut [S], reg: R);
}
/// Generating Mask Registers
pub trait SimdMask<S>: SimdReg<S> {
    unsafe fn cmp_gt(&self,a:Self::Reg,b:Self::Reg) -> Self::Mask;
    unsafe fn cmp_eq(&self,a:Self::Reg,b:Self::Reg) -> Self::Mask;
    unsafe fn select(&self,mask:Self::Mask,a:Self::Reg,b:Self::Reg) -> Self::Reg;
    unsafe fn mask_zero(&self,m:Self::Mask,a:Self::Reg) -> Self::Reg;
    unsafe fn tail_mask(&self,index: usize, total: usize) -> Self::Mask;
}
/// Reinterpreting the Bit Sequence of SIMD Registers
pub trait SimdReinterpret<SS,SD>: SimdReg<SS> + SimdReg<SD> {
    /// # Arguments
    /// * `reg` - SIMD register to reinterpret
    unsafe fn reinterpret(&self,reg:<Self as SimdReg<SS>>::Reg) -> <Self as SimdReg<SD>>::Reg;
}
/// Upcasting the Type of a SIMD Register
pub trait SimdPromote<SS,SD>: SimdReg<SS> +
                              SimdReg<SD> +
                              SimdAdd<SD,SD,SD> where Self: Sized {
    type Output: FoldRegs<SD,Self>;
    /// # Arguments
    /// * `reg` - SIMD register to promote
    unsafe fn promotion(&self, reg:<Self as SimdReg<SS>>::Reg) -> <Self as SimdPromote<SS,SD>>::Output;
}
/// Downcasting the Type of a SIMD Register
pub trait SimdDemote<SS,SD>: SimdReg<SS> +
                             SimdReg<SD> +
                             SimdAdd<SS,SS,SS> where Self: Sized {
    type Input: FoldRegs<SS,Self>;
    /// # Arguments
    /// * `reg` - SIMD register to demote
    unsafe fn demotion(&self, reg:Self::Input) -> <Self as SimdReg<SD>>::Reg;
}
/// Converting the Type of SIMD Registers
pub trait SimdConvert<SS,SD>: SimdReg<SS> +
                              SimdReg<SD> +
                              SimdAdd<SD,SD,SD> where Self: Sized {
    type Input: Copy;
    type Output: FoldRegs<SD,Self>;
    /// # Arguments
    /// * `reg` - SIMD register to convert
    unsafe fn convert(&self,reg:Self::Input) -> <Self as SimdConvert<SS,SD>>::Output;
}
/// Upcast the registers for each element of a vector
pub trait SimdPromoteVector<SS,SD> {
    /// # Arguments
    /// * `s` - SIMD vector to upcast
    unsafe fn promotion_vector<'a,const N: usize>(&self, s:VectorView<'a,SS,N>) -> OwnedVector<SD,N>;
}
/// Downcast the registers for each element of a vector
pub trait SimdDemoteVector<SS,SD> {
    /// # Arguments
    /// * `s` - SIMD vector to downcast
    unsafe fn demotion_vector<'a,const N: usize>(&self, s:VectorView<'a,SS,N>) -> OwnedVector<SD,N>;
}
/// Converting type the registers for each element of a vector
pub trait SimdConvertVector<SS,SD> {
    /// # Arguments
    /// * `s` - SIMD vector to convert
    unsafe fn convert_vector<'a,const N: usize>(&self, s:VectorView<'a,SS,N>) -> OwnedVector<SD,N>;
}
/// Returns the SIMD registers with their signs inverted
pub trait SimdNeg<S>: SimdReg<S> {
    /// # Arguments
    /// * `v` - SIMD register
    fn neg(&self,v:Self::Reg) -> Self::Reg;
}
/// Returns the result of applying multiplication and addition simultaneously to the SIMD registers
pub trait SimdMulAdd<SL,SR,SO>:
    SimdReg<SL> +
    SimdReg<SR> +
    SimdReg<SO> + SimdMul<SL,SR,SO>
    where <Self as SimdReg<SO>>::Reg: Copy {
    type Acc: FoldRegs<SO,Self>;
    /// Returns an accumulator initialized to zero
    unsafe fn zero_acc(&self) -> Self::Acc;
    /// Returns the result of applying multiplication and addition simultaneously to the SIMD registers
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `acc` - Accumulator
    unsafe fn mul_add(&self,l:<Self as SimdReg<SL>>::Reg,
               r:<Self as SimdReg<SR>>::Reg,
               acc:Self::Acc) -> Self::Acc;
}
/// Returns a partial dot product using SIMD registers
pub trait SimdPartialDot<SL,SR,SO>: SimdReg<SL> +
                                    SimdReg<SR> +
                                    SimdReg<SO> +
                                    SimdAdd<SO,SO,SO> + Backend + Sized {
    type Output: FoldRegs<SO,Self>;
    /// Returns an accumulator initialized to zero
    unsafe fn zero_acc(&self) -> <Self as SimdPartialDot<SL,SR,SO>>::Output;
    /// Returns a partial dot product using SIMD registers
    /// # Arguments
    /// * `l` - Left-hand side
    /// * `r` - Right-hand side
    /// * `acc` - Accumulator
    unsafe fn partial_dot(&self,l:<Self as SimdReg<SL>>::Reg,r:<Self as SimdReg<SR>>::Reg,
                   acc:<Self as SimdPartialDot<SL,SR,SO>>::Output) -> <Self as SimdPartialDot<SL,SR,SO>>::Output;
}
/// Returns a zero-initialized SIMD register
pub trait SimdZero<S>: SimdReg<S> {
    unsafe fn zero() -> <Self as SimdReg<S>>::Reg;
}
/// A marker trait that indicates you are implementing backend functionality yourself
pub trait NativeBackend: Backend {}

pub(crate) mod private {
    use crate::backend::autoselect::AutoSelect;
    use crate::backend::common::Backend;
    use crate::error::InstantiationError;

    /// The implementation responsible for converting backend-independent types
    /// into types bound to a specific backend and returning them
    pub trait BindBackendBase: Sized {
        /// Backend-bound types
        type Output<BE: Backend>: 'static;
        /// Binds a backend-independent type to a specific backend
        fn bind<BE: Backend>(self) -> Result<Self::Output<BE>,InstantiationError>;

        /// Binds a backend-independent type to the auto-selected backend
        fn bind_auto(self) -> Result<Self::Output<AutoSelect>,InstantiationError> {
            self.bind()
        }
    }
}
/// A feature that converts and returns a backend-independent type into a type bound to a specific backend
pub trait BindBackend: BindBackendBase {
}
/// Trait Implemented when operation is supported
pub trait SupportedOperation {
    /// Kind of operation
    type Kind;
}
pub trait LinearCombination<R,C> {
    fn linear_combination<'b>(&mut self, lines: &'b [(R,C)]);
}
/// A trait that defines the calculation of Dot Product
pub trait Dot<R,O> {
    /// Returns the dot product of two vectors
    /// # Arguments
    /// * `r` - Right-hand side
    fn dot(&self,r:R) -> O;
}
/// A trait that defines the calculation of matrix multiplication
pub trait Product<T,O> {
    fn product(&self, r: T) -> O;
}
/// A trait that represents the map onto the product of matrix operations
pub trait MapProduct<T,SO> {
    /// output.
    type Output<MO>;
    /// dimension of the output.
    type Dim: Dim;
    fn map_product<MP,MO>(&self, r: T,mapper:MP) -> Self::Output<MO>
        where MP: Mapper<Self::Dim,SO,MO>, MO: Clone + Copy + Default + 'static;
}
/// A characteristic that defines a horizontal sum
pub trait HSum<S> {
    fn hsum(&self) -> S;
}
/// A characteristic that defines a horizontal max
pub trait HMax<S> {
    fn hmax(&self) -> S;
}
/// A characteristic that defines a horizontal min
pub trait HMin<S> {
    fn hmin(&self) -> S;
}
/// A trait that transposes a matrix
pub trait Transpose<T,const N: usize, const M: usize> where Self: MatrixSize<N,M> {
    type Output: MatrixSize<M,N>;
    fn transpose(self) -> Self::Output;
}
/// A trait that converts a matrix to column major order
pub trait ToColumnMajor<T,const N: usize, const M: usize> where Self: MatrixSize<N,M> {
    type Output: MatrixSize<N,M>;
    fn to_column_major(self) -> Self::Output;
}
/// A trait that represents a mapper for calculation results
pub trait Mapper<D: Dim,SI,SO> {
    /// Map an input to an output
    fn map(&mut self,i:SI) -> SO;
}
/// A trait that represents a loader for reading data from a container with a specific number of dimensions and size
pub trait Loader<D: Dim> {
    /// Type of the Loaded Value
    type Output;

    /// Load data from the container
    fn load(&mut self) -> Self::Output;
}
/// Traits that represent the size of matrices and vectors
pub trait Dim {}
/// A trait that represents the number of elements in a specific dimension of a matrix or vector
pub trait DimOne {}
/// A trait that defines the dimension of a matrix
pub trait MatrixSize<const N: usize,const M: usize> {
}
/// A marker trait that indicates that the implemented type is a scalar type
pub trait IsScalar {}
/// A trait that treats a type as a bit string and performs a bitwise AND operation
pub trait BitsBitAnd {
    /// Types for Representing Bits
    type Bits;

    /// # Arguments
    /// * `m` - Bit mask
    fn bits_bitand(self,m:Self::Bits) -> Self;
}
/// A trait that treats a type as a bit string and performs a bitwise OR operation
pub trait BitsBitOr {
    /// Types for Representing Bits
    type Bits;

    /// # Arguments
    /// * `m` - Bit mask
    fn bits_bitor(self,m:Self::Bits) -> Self;
}
/// A trait that treats a type as a bit string and performs a bitwise XOR operation
pub trait BitsBitXor {
    /// Types for Representing Bits
    type Bits;

    /// # Arguments
    /// * `m` - Bit mask
    fn bits_bitxor(self,m:Self::Bits) -> Self;
}
/// A trait that defines an operation to invert a bit sequence bit by bit
pub trait BitsBitNot {

    fn bits_bitnot(self) -> Self;
}
/// A trait that defines an operation that treats a type as a bit sequence and shifts it to the left
pub trait BitsShl {
    /// # Arguments
    /// * `w` - Shift width
    fn bits_shl(self,w:usize) -> Self;
}
/// A trait that defines an operation that treats a type as a bit sequence and shifts it to the right
pub trait BitsShr {
    /// # Arguments
    /// * `w` - Shift width
    fn bits_shr(self,w:usize) -> Self;
}
/// A trait that defines operations to force a type cast using `as`
pub trait Assume<T> {
    fn assume(self) -> T;
}
/// A trait that represents the number of SIMD registers owned by `Regs`
pub trait RegsCount {
    const REGS_COUNT: usize;
}
/// A trait that defines an operation to fold multiple registers into a single register
pub trait FoldRegs<S,BE: SimdReg<S> + SimdAdd<S,S,S>>
    where <BE as SimdReg<S>>::Reg: Copy {
    /// # Arguments
    /// * `backend` - Backend to use for folding
    fn fold(&self,backend: &BE) -> <BE as SimdReg<S>>::Reg;
}
/// A trait that defines type upcasts
pub trait Promote<SD> {
    fn promotion(self) -> SD;
}
/// A trait that defines type downcasts
pub trait Demote<SD> {
    fn demotion(self) -> SD;
}
/// Trait for Representing Signs
pub trait Sign: Debug + Clone + Copy {
    /// Type of mask used for sign inversion
    type Mask: Copy;
    fn plus() -> Self;
    fn minus() -> Self;
    fn mask(&self) -> Self::Mask;
}
/// A type that represents an abstract operator for combining and applying arbitrary operations
pub trait BinaryOperator: 'static
    where Self: Sized {
    /// Scalar type on the left-hand side
    type Lhs: Copy;
    /// Scalar type on the right-hand side
    type Rhs: Copy;
    /// Scalar type on the output
    type Output: Copy;

    /// Combine the operation on the left-hand side with the subsequent operation
    fn compose<F: Fn(Self) -> OP,OP,>(self, f: F) -> OP where OP: BinaryOperator;
}
/// A type representing an abstract operator for combining or applying arbitrary unary operations
pub trait UnaryOperator: 'static
    where Self: Sized {
    /// Scalar type on the input.
    type Input: Copy;
    /// Scalar type on the output.
    type Output: Copy;

    /// Combine the unary operation on the left-hand side with the operation immediately following it
    fn compose<F: Fn(Self) -> OP,OP,>(self, f: F) -> OP where OP: UnaryOperator;
}
/// Conversion from an abstract operator object to an operator object that actually performs calculations
pub trait ToSimdBinaryOperator<BE>: BinaryOperator
    where Self: Sized,
          BE: Backend + NativeBackend {

    type NativeOperator: SimdBinaryOperator<BE,Self::Lhs,Self::Rhs,ScalarOutput=Self::Output>;

    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator;
}
/// Conversion from an abstract operator object for unary operators to an operator object
/// that actually performs the calculation
pub trait ToSimdUnaryOperator<BE>: UnaryOperator
    where Self: Sized,
          BE: Backend + NativeBackend {

    type NativeOperator: SimdUnaryOperator<BE,Self::Input,ScalarOutput=Self::Output>;

    fn to_simd_operator(&self,backend:&BE) -> Self::NativeOperator;
}
/// A trait that represents the ability to perform an arbitrary binary operation and
/// a subsequent operation on vectors and similar data types
pub trait BinaryQuery<BE,R,SL,SR,SO>
    where BE: Backend,
          SO: 'static {
    type Output;
    fn query<OP>(self, rhs: R, op: OP) -> Self::Output
        where BE: SimdCombinationQueryVector<OP,SL,SR,SO>;
}
/// A trait that represents the ability to perform an arbitrary unary operation and
/// a subsequent operation on vectors and similar data types
pub trait UnaryQuery<BE,SI,SO>
    where BE: Backend,
          SO: 'static {
    type Output;
    fn unary_query<OP>(self, op: OP) -> Self::Output
    where BE: SimdUnaryCombinationQueryVector<OP,SI,SO>;
}
pub(crate) mod kernel {
    use crate::backend::common::Backend;
    use crate::traits::{NativeBackend, SimdBinaryOperator, SimdUnaryOperator};
    use crate::{OwnedVector, VectorView};

    /// The trait to apply combination operators to vectors kernel
    pub trait SimdCombinationQueryVectorKernel<OP, SL, SR, SO>
        where OP: SimdBinaryOperator<Self, SL, SR, ScalarOutput = SO>,
              Self: Backend + NativeBackend {
        ///
        /// # Arguments
        /// * `l` - Left hand side
        /// * `r` - Right hand side
        fn combination_query_vector_kernel<'a, 'b, const N: usize, const LANES: usize>(
            &self, l: VectorView<'a, SL, N>, r: VectorView<'b, SR, N>, operator: OP
        ) -> OwnedVector<SO, N>;
    }

    /// The trait to apply combination unary operators to vectors kernel
    pub trait SimdUnaryCombinationQueryVectorKernel<OP, SI, SO>
        where OP: SimdUnaryOperator<Self, SI, ScalarOutput = SO>,
              Self: Backend + NativeBackend {
        ///
        /// # Arguments
        /// * `l` - Left hand side
        /// * `r` - Right hand side
        fn unary_combination_query_vector_kernel<'a, 'b, const N: usize, const LANES: usize>(
            &self, i: VectorView<'a, SI, N>, operator: OP
        ) -> OwnedVector<SO, N>;
    }
}
