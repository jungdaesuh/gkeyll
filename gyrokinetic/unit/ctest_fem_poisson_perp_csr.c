// Test the map from local stencil entries to batched CSR positions used to update the LHS
// of the perpendicular FEM solver on the GPU: searching only plane 0 and shifting its
// positions for the other planes gives the map of searching every plane.
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_fem_poisson_perp.h>
#include <gkyl_fem_poisson_perp_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static bool
csr_maps_equal(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  bool ok = a->ncomp == b->ncomp && a->size == b->size;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (ok && gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(rng, iter.idx);
    const long *da = gkyl_array_cfetch(a, loc), *db = gkyl_array_cfetch(b, loc);
    for (int k = 0; k < a->ncomp; ++k) {
      ok = ok && da[k] == db[k];
    }
  }
  return ok;
}

static void
check_csr_map(struct gkyl_poisson_bc bcs, bool bias)
{
  int cells[] = {6, 5, 4};
  double lower[] = {0.0, 0.0, -M_PI}, upper[] = {1.0, 1.0, M_PI};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 3, 1);
  int ghost[] = {1, 1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // A permittivity tensor (xx, xy, yy) that varies from cell to cell and plane to plane.
  int nb = basis.num_basis;
  struct gkyl_array *eps = gkyl_array_new(GKYL_DOUBLE, 3 * nb, local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double *e = gkyl_array_fetch(eps, gkyl_range_idx(&local, iter.idx));
    double w = 1.0 + 0.1 * iter.idx[0] + 0.03 * iter.idx[1] + 0.2 * iter.idx[2];
    e[0] = 2.0 * sqrt(2.0) * w;
    e[nb] = 0.1 * w;
    e[2 * nb] = 2.0 * sqrt(2.0) * (2.0 - 0.05 * iter.idx[2]);
  }

  struct gkyl_poisson_bias_line line = {
    .perp_dirs = {0, 2},
    .perp_coords = {0.5, -M_PI},
    .val = 0.0,
  };
  struct gkyl_poisson_bias_line_list bll = {.num_bias_line = 1, .bl = &line};

  struct gkyl_fem_poisson_perp *up =
    gkyl_fem_poisson_perp_new(&local, &grid, basis, &bcs, bias ? &bll : 0, eps, 0, false);

  struct gkyl_array *shared = fem_poisson_perp_csr_val_idx_ho_new(up, true);
  struct gkyl_array *searched = fem_poisson_perp_csr_val_idx_ho_new(up, false);
  TEST_CHECK(csr_maps_equal(shared, searched, &local));

  // Every entry of the stencil is a nonzero of its plane's problem.
  size_t nnz = gkyl_mat_triples_size(up->tri[0]);
  bool in_range = true;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long paridx = iter.idx[2] - local.lower[2];
    const long *m = gkyl_array_cfetch(shared, gkyl_range_idx(&local, iter.idx));
    for (int k = 0; k < nb * nb; ++k) {
      in_range = in_range && m[k] >= paridx * (long)nnz && m[k] < (paridx + 1) * (long)nnz;
    }
  }
  TEST_CHECK(in_range);

  gkyl_array_release(shared);
  gkyl_array_release(searched);
  gkyl_fem_poisson_perp_release(up);
  gkyl_array_release(eps);
}

static void
test_csr_map_dirichletx_periodicy(void)
{
  struct gkyl_poisson_bc bcs = {
    .lo_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_PERIODIC},
    .up_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_PERIODIC},
    .lo_value = {{.v = {0.0}}, {.v = {0.0}}},
    .up_value = {{.v = {0.0}}, {.v = {0.0}}},
  };
  check_csr_map(bcs, false);
}

static void
test_csr_map_neumannx_dirichlety(void)
{
  struct gkyl_poisson_bc bcs = {
    .lo_type = {GKYL_POISSON_NEUMANN, GKYL_POISSON_DIRICHLET},
    .up_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_DIRICHLET},
    .lo_value = {{.v = {0.0}}, {.v = {0.0}}},
    .up_value = {{.v = {0.0}}, {.v = {0.0}}},
  };
  check_csr_map(bcs, false);
}

static void
test_csr_map_periodicx_periodicy(void)
{
  struct gkyl_poisson_bc bcs = {
    .lo_type = {GKYL_POISSON_PERIODIC, GKYL_POISSON_PERIODIC},
    .up_type = {GKYL_POISSON_PERIODIC, GKYL_POISSON_PERIODIC},
  };
  check_csr_map(bcs, false);
}

static void
test_csr_map_dirichletx_dirichlety_bias(void)
{
  struct gkyl_poisson_bc bcs = {
    .lo_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_DIRICHLET},
    .up_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_DIRICHLET},
    .lo_value = {{.v = {0.0}}, {.v = {0.0}}},
    .up_value = {{.v = {0.0}}, {.v = {0.0}}},
  };
  check_csr_map(bcs, true);
}

TEST_LIST = {
  {"csr_map_dirichletx_periodicy", test_csr_map_dirichletx_periodicy},
  {"csr_map_neumannx_dirichlety", test_csr_map_neumannx_dirichlety},
  {"csr_map_periodicx_periodicy", test_csr_map_periodicx_periodicy},
  {"csr_map_dirichletx_dirichlety_bias", test_csr_map_dirichletx_dirichlety_bias},
  {NULL, NULL}
};
