#![cfg(any(target_arch = "x86", target_arch = "x86_64"))] // NEON backend is a placeholder (unreachable!()): run these tests on x86 only
use simdoperator::Vector;

#[test]
fn test_vector_add_avx2() {
    let data_a: [f64; 3] = [1.0, 2.0, 3.0];
    // Direct view construction for AVX2 backend tests
    let a: Vector<f64, 3> = <Vector<f64, 3>>::try_from(&data_a).unwrap();

    let data_b: [f64; 3] = [4.0, 5.0, 6.0];
    let b: Vector<f64, 3> = <Vector<f64, 3>>::try_from(&data_b).unwrap();

    // Verify AVX2 path for Addition
    let c = a + b;
    assert_eq!(c.as_ref(), &[5.0, 7.0, 9.0]);
}

#[test]
fn test_vector_sub_avx2() {
    // Added Subtraction test to ensure backend trait validation coverage
    let data_a: [f64; 3] = [4.0, 5.0, 6.0];
    let a: Vector<f64, 3> = <Vector<f64, 3>>::try_from(&data_a).unwrap();

    let data_b: [f64; 3] = [1.0, 2.0, 3.0];
    let b: Vector<f64, 3> = <Vector<f64, 3>>::try_from(&data_b).unwrap();

    // Verify AVX2 path for Subtraction
    let c = a - b;
    assert_eq!(c.as_ref(), &[3.0, 3.0, 3.0]);
}

#[test]
fn test_vector_scalar_mul_avx2() {
    // Added Scalar Mul test (Vector-Vector mul is unimplemented for f64)
    let data_a: [f64; 3] = [2.0, 3.0, 4.0];
    let a: Vector<f64, 3> = <Vector<f64, 3>>::try_from(&data_a).unwrap();

    // Verify AVX2 path for Scalar Multiplication
    let c = a * 2.0;
    assert_eq!(c.as_ref(), &[4.0, 6.0, 8.0]);
}

/*
#[test]
fn test_matrix_mul_avx2() {
    // Matrix multiplication is not yet implemented
    let data_m1: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; 
    let m1: Matrix<f64, 3, 3> = <Matrix<f64, 3, 3>>::try_from(data_m1.as_ref()).unwrap();

    let data_m2: [f64; 9] = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let m2: Matrix<f64, 3, 3> = <Matrix<f64, 3, 3>>::try_from(data_m2.as_ref()).unwrap();

    let res = m1 * m2;
    assert_eq!(res, &data_m2);
}
*/
