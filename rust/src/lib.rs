use std::collections::HashSet;

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_edge_index, m)?)?;
    m.add_function(wrap_pyfunction!(farthest_point_sampling, m)?)?;
    Ok(())
}

/// Build a deduplicated, undirected edge index from cell connectivity.
///
/// Args:
///     blocks: list of (n_cells, nodes_per_cell) int64 connectivity arrays
///     edge_defs: list of (n_local_edges, 2) int64 local edge definitions
///
/// Returns:
///     (2, E) int64 array — bidirectional, sorted, no duplicates
#[pyfunction]
fn build_edge_index<'py>(
    py: Python<'py>,
    blocks: Vec<PyReadonlyArray2<'py, i64>>,
    edge_defs: Vec<PyReadonlyArray2<'py, i64>>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if blocks.len() != edge_defs.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "blocks and edge_defs must have the same length",
        ));
    }

    let mut edge_set: HashSet<(i64, i64)> = HashSet::new();

    for (block, edges) in blocks.iter().zip(edge_defs.iter()) {
        let conn = block.as_array();
        let local_edges = edges.as_array();
        let n_cells = conn.nrows();
        let n_local = local_edges.nrows();

        for cell_idx in 0..n_cells {
            for edge_idx in 0..n_local {
                let li = local_edges[[edge_idx, 0]] as usize;
                let lj = local_edges[[edge_idx, 1]] as usize;
                let a = conn[[cell_idx, li]];
                let b = conn[[cell_idx, lj]];
                // Canonical form for deduplication
                let canonical = if a < b { (a, b) } else { (b, a) };
                edge_set.insert(canonical);
            }
        }
    }

    if edge_set.is_empty() {
        return Ok(Array2::<i64>::zeros((2, 0)).into_pyarray(py));
    }

    // Sort for deterministic output
    let mut canonical: Vec<(i64, i64)> = edge_set.into_iter().collect();
    canonical.sort_unstable();

    let n_unique = canonical.len();
    let n_edges = n_unique * 2; // both directions
    let mut edge_index = Array2::<i64>::zeros((2, n_edges));

    for (idx, &(a, b)) in canonical.iter().enumerate() {
        // Forward direction
        edge_index[[0, idx]] = a;
        edge_index[[1, idx]] = b;
        // Reverse direction
        edge_index[[0, idx + n_unique]] = b;
        edge_index[[1, idx + n_unique]] = a;
    }

    Ok(edge_index.into_pyarray(py))
}

/// Farthest point sampling on a point cloud.
///
/// Args:
///     positions: (N, D) float32 array of point coordinates
///     num_points: number of points to select
///
/// Returns:
///     (K,) int64 array of selected indices
#[pyfunction]
fn farthest_point_sampling<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f32>,
    num_points: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let pos = positions.as_array();
    let n = pos.nrows();
    let d = pos.ncols();
    let k = num_points.min(n);

    let mut selected = vec![0i64; k];
    let mut distances = vec![f32::INFINITY; n];

    // Start from first point
    selected[0] = 0;

    for i in 1..k {
        let last_idx = selected[i - 1] as usize;

        // Update min distances from the last selected point
        for j in 0..n {
            let mut dist_sq: f32 = 0.0;
            for dim in 0..d {
                let diff = pos[[j, dim]] - pos[[last_idx, dim]];
                dist_sq += diff * diff;
            }
            if dist_sq < distances[j] {
                distances[j] = dist_sq;
            }
        }

        // Pick the point with maximum min-distance
        let mut best_idx = 0usize;
        let mut best_dist = -1.0f32;
        for j in 0..n {
            if distances[j] > best_dist {
                best_dist = distances[j];
                best_idx = j;
            }
        }
        selected[i] = best_idx as i64;
    }

    let result = ndarray::Array1::from(selected);
    Ok(result.into_pyarray(py))
}
