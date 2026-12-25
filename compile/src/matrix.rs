//! The linear algebra that layers need. Matrices are square, row after row, and symmetric.

/// The lower triangle L with L * L' = the matrix, or None if it is not positive definite.
pub fn cholesky(matrix: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (row, other) = (&l[i * n..i * n + j], &l[j * n..j * n + j]);
            let left = matrix[i * n + j] - row.iter().zip(other).map(|(a, b)| a * b).sum::<f64>();
            l[i * n + j] = if i == j {
                // What rounding leaves of a singular matrix counts as nothing.
                if left.is_nan() || left <= 1e-14 * matrix[i * n + i].abs() {
                    return None;
                }
                left.sqrt()
            } else {
                left / l[j * n + j]
            };
        }
    }
    Some(l)
}

/// L * y = b.
pub fn forward(l: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        let known: f64 = l[i * n..i * n + i].iter().zip(&y).map(|(a, y)| a * y).sum();
        y.push((b[i] - known) / l[i * n + i]);
    }
    y
}

/// L * L' * x = b.
pub fn solve(l: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut x = forward(l, b);
    for i in (0..n).rev() {
        let known: f64 = (i + 1..n).map(|k| l[k * n + i] * x[k]).sum();
        x[i] = (x[i] - known) / l[i * n + i];
    }
    x
}

/// Sample covariance of the columns of `rows`, and their means.
pub fn covariance(rows: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let (n, count) = (rows[0].len(), rows.len() as f64);
    let means: Vec<f64> = (0..n).map(|i| rows.iter().map(|r| r[i]).sum::<f64>() / count).collect();
    let mut out = vec![0.0; n * n];
    for row in rows {
        for i in 0..n {
            for j in 0..=i {
                out[i * n + j] += (row[i] - means[i]) * (row[j] - means[j]);
            }
        }
    }
    for i in 0..n {
        for j in 0..=i {
            out[i * n + j] /= count - 1.0;
            out[j * n + i] = out[i * n + j];
        }
    }
    (out, means)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solving() {
        let l = cholesky(&[4.0, 2.0, 2.0, 5.0], 2).unwrap();
        assert_eq!(l, [2.0, 0.0, 1.0, 2.0]);
        assert_eq!(solve(&l, &[8.0, 12.0]), [1.0, 2.0]);
        assert_eq!(cholesky(&[1.0, 1.0, 1.0, 1.0], 2), None);
        assert_eq!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2), None);
        assert_eq!(cholesky(&[f64::NAN], 1), None);
    }

    #[test]
    fn covariances() {
        let (found, means) = covariance(&[vec![1.0, 2.0], vec![2.0, 6.0], vec![3.0, 4.0]]);
        assert_eq!((found, means), (vec![1.0, 1.0, 1.0, 4.0], vec![2.0, 4.0]));
    }
}
