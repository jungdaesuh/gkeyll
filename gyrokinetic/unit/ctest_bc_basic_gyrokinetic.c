// Tests for the gyrokinetic basic-BC updater (gkyl_bc_basic_gyrokinetic).
//
// 1) Constructor field checks: dir/edge/cdim/bctype recorded, skin/ghost
//    range pointers stored.
// 2) COPY-BC advance compute check: fill the skin cell with known values,
//    run the updater, and verify the ghost cell ends up holding an exact
//    copy of the skin data (the COPY boundary condition).
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bc_basic_gyrokinetic.h>
#include <gkyl_bc_basic_gyrokinetic_priv.h>
#include <gkyl_gk_bc_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

// Build a 1D conf grid + skin/ghost ranges at the given edge.
static void
setup_1x(
  enum gkyl_edge_loc edge, struct gkyl_basis *basis, struct gkyl_range *local,
  struct gkyl_range *local_ext, struct gkyl_range *skin_r, struct gkyl_range *ghost_r
)
{
  int cells[] = {8};
  int ghost[] = {1};
  double lower[] = {0.0}, upper[] = {1.0};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  gkyl_create_grid_ranges(&grid, ghost, local_ext, local);

  gkyl_cart_modal_serendip(basis, 1, 1);

  gkyl_skin_ghost_ranges(skin_r, ghost_r, 0, edge, local_ext, ghost);
}

void
test_bc_basic_ctor()
{
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext, skin_r, ghost_r;
  setup_1x(GKYL_LOWER_EDGE, &basis, &local, &local_ext, &skin_r, &ghost_r);

  struct gkyl_bc_basic_gyrokinetic *bc = gkyl_bc_basic_gyrokinetic_new(
    0, GKYL_LOWER_EDGE, GKYL_BC_GK_SPECIES_COPY, &basis, &skin_r, &ghost_r, basis.num_basis, 1,
    false
  );

  TEST_CHECK(bc != NULL);
  TEST_CHECK(bc->dir == 0);
  TEST_CHECK(bc->cdim == 1);
  TEST_CHECK(bc->edge == GKYL_LOWER_EDGE);
  TEST_CHECK(bc->bctype == GKYL_BC_GK_SPECIES_COPY);
  TEST_CHECK(bc->skin_r == &skin_r);
  TEST_CHECK(bc->ghost_r == &ghost_r);
  TEST_CHECK(bc->use_gpu == false);
  TEST_CHECK(bc->array_copy_func != NULL);

  gkyl_bc_basic_gyrokinetic_release(bc);
}

// Verify that applying a COPY BC fills the ghost cell with an exact copy of
// the skin cell.
static void
check_copy_advance(enum gkyl_edge_loc edge)
{
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext, skin_r, ghost_r;
  setup_1x(edge, &basis, &local, &local_ext, &skin_r, &ghost_r);

  int nc = basis.num_basis; // 2 for 1x p1

  struct gkyl_array *f = gkyl_array_new(GKYL_DOUBLE, nc, local_ext.volume);
  gkyl_array_clear(f, 0.0);

  // Buffer big enough to hold the skin cells.
  long buff_sz = skin_r.volume;
  struct gkyl_array *buff = gkyl_array_new(GKYL_DOUBLE, nc, buff_sz);
  gkyl_array_clear(buff, 0.0);

  // Fill the skin cell with known, distinct values.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &skin_r);
  while (gkyl_range_iter_next(&iter)) {
    long sidx = gkyl_range_idx(&skin_r, iter.idx);
    double *fs = gkyl_array_fetch(f, sidx);
    for (int c = 0; c < nc; c++) {
      fs[c] = 10.0 + c + 0.5;
    }
  }

  struct gkyl_bc_basic_gyrokinetic *bc = gkyl_bc_basic_gyrokinetic_new(
    0, edge, GKYL_BC_GK_SPECIES_COPY, &basis, &skin_r, &ghost_r, nc, 1, false
  );

  gkyl_bc_basic_gyrokinetic_advance(bc, buff, f);

  // Ghost cell should now equal the skin values.
  gkyl_range_iter_init(&iter, &ghost_r);
  while (gkyl_range_iter_next(&iter)) {
    long gidx = gkyl_range_idx(&ghost_r, iter.idx);
    const double *fg = gkyl_array_cfetch(f, gidx);
    for (int c = 0; c < nc; c++) {
      TEST_CHECK(gkyl_compare(fg[c], 10.0 + c + 0.5, 1e-14));
    }
  }

  gkyl_bc_basic_gyrokinetic_release(bc);
  gkyl_array_release(f);
  gkyl_array_release(buff);
}

void
test_bc_basic_copy_lower()
{
  check_copy_advance(GKYL_LOWER_EDGE);
}
void
test_bc_basic_copy_upper()
{
  check_copy_advance(GKYL_UPPER_EDGE);
}

void
test_bc_basic_ctor_upper_reflect()
{
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext, skin_r, ghost_r;
  setup_1x(GKYL_UPPER_EDGE, &basis, &local, &local_ext, &skin_r, &ghost_r);

  struct gkyl_bc_basic_gyrokinetic *bc = gkyl_bc_basic_gyrokinetic_new(
    0, GKYL_UPPER_EDGE, GKYL_BC_GK_SPECIES_REFLECT, &basis, &skin_r, &ghost_r, basis.num_basis, 1,
    false
  );

  TEST_CHECK(bc != NULL);
  TEST_CHECK(bc->edge == GKYL_UPPER_EDGE);
  TEST_CHECK(bc->bctype == GKYL_BC_GK_SPECIES_REFLECT);

  gkyl_bc_basic_gyrokinetic_release(bc);
}

#ifdef GKYL_HAVE_CUDA
// Verify exact CPU vs GPU parity across COPY, ABSORB, REFLECT, BOUNDARY_VALUE,
// FIXED_FUNC (3x2v gkhyb p1) and FIELD_BOUNDARY_VALUE (3x ser p1), plus
// cudaLimitStackSize invariance.
static void
test_bc_basic_gk_3x2v_stack_dev(void)
{
  size_t stack_before = 0, stack_after = 0;
  cudaDeviceGetLimit(&stack_before, cudaLimitStackSize);

  // --- Phase-space 3x2v gkhyb p1 tests ---
  int pcells[] = {2, 2, 2, 4, 2};
  int pghost[] = {1, 1, 1, 0, 0};
  double plo[] = {0.0, 0.0, -1.0, -2.0, 0.0};
  double pup[] = {1.0, 1.0, 1.0, 2.0, 1.0};
  struct gkyl_rect_grid pgrid;
  gkyl_rect_grid_init(&pgrid, 5, plo, pup, pcells);
  struct gkyl_range plocal, plocal_ext;
  gkyl_create_grid_ranges(&pgrid, pghost, &plocal_ext, &plocal);

  struct gkyl_basis pbasis_ho;
  gkyl_cart_modal_gkhybrid(&pbasis_ho, 3, 2);
  struct gkyl_basis *pbasis_dev = gkyl_cart_modal_gkhybrid_cu_dev_new(3, 2);
  int pnc = pbasis_ho.num_basis;

  struct gkyl_array *f_init = gkyl_array_new(GKYL_DOUBLE, pnc, plocal_ext.volume);
  for (long i = 0; i < plocal_ext.volume; i++) {
    double *v = gkyl_array_fetch(f_init, i);
    for (int c = 0; c < pnc; c++) {
      v[c] = sin(0.13 * (double)(i + 1) + 0.37 * (double)(c + 1));
    }
  }

  enum gkyl_gyrokinetic_bc_type phase_bcs[] = {
    GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_ABSORB, GKYL_BC_GK_SPECIES_REFLECT,
    GKYL_BC_GK_SPECIES_BOUNDARY_VALUE, GKYL_BC_GK_SPECIES_FIXED_FUNC
  };
  enum gkyl_edge_loc edges[] = {GKYL_LOWER_EDGE, GKYL_UPPER_EDGE};

  for (int b = 0; b < 5; b++) {
    int dir = (phase_bcs[b] == GKYL_BC_GK_SPECIES_REFLECT) ? 2 : (b % 3);
    for (int e = 0; e < 2; e++) {
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edges[e], &plocal_ext, pghost);

      struct gkyl_array *f_ho = gkyl_array_new(GKYL_DOUBLE, pnc, plocal_ext.volume);
      struct gkyl_array *f_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, pnc, plocal_ext.volume);
      struct gkyl_array *f_dev_ho = gkyl_array_new(GKYL_DOUBLE, pnc, plocal_ext.volume);
      struct gkyl_array *buf_ho = gkyl_array_new(GKYL_DOUBLE, pnc, skin_r.volume);
      struct gkyl_array *buf_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, pnc, skin_r.volume);
      gkyl_array_copy(f_ho, f_init);
      gkyl_array_copy(f_dev, f_init);
      gkyl_array_clear(buf_ho, 0.0);
      gkyl_array_clear(buf_dev, 0.0);

      struct gkyl_bc_basic_gyrokinetic *bc_ho = gkyl_bc_basic_gyrokinetic_new(
        dir, edges[e], phase_bcs[b], &pbasis_ho, &skin_r, &ghost_r, pnc, 3, false
      );
      struct gkyl_bc_basic_gyrokinetic *bc_dev = gkyl_bc_basic_gyrokinetic_new(
        dir, edges[e], phase_bcs[b], pbasis_dev, &skin_r, &ghost_r, pnc, 3, true
      );

      if (phase_bcs[b] == GKYL_BC_GK_SPECIES_FIXED_FUNC) {
        gkyl_bc_basic_gyrokinetic_buffer_fixed_func(bc_ho, buf_ho, f_ho);
        gkyl_bc_basic_gyrokinetic_buffer_fixed_func(bc_dev, buf_dev, f_dev);
        // Zero ghost cells before advance so advance proves copy_from_buffer works.
        gkyl_array_clear_range(f_ho, 0.0, &ghost_r);
        gkyl_array_clear_range(f_dev, 0.0, &ghost_r);
      }

      gkyl_bc_basic_gyrokinetic_advance(bc_ho, buf_ho, f_ho);
      gkyl_bc_basic_gyrokinetic_advance(bc_dev, buf_dev, f_dev);
      gkyl_array_copy(f_dev_ho, f_dev);

      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        long gidx = gkyl_range_idx(&ghost_r, iter.idx);
        const double *vh = gkyl_array_cfetch(f_ho, gidx);
        const double *vd = gkyl_array_cfetch(f_dev_ho, gidx);
        for (int c = 0; c < pnc; c++) {
          TEST_CHECK(gkyl_compare(vh[c], vd[c], 1e-13));
          TEST_MSG("bctype=%d edge=%d c=%d: ho=%.15e dev=%.15e", phase_bcs[b], e, c, vh[c], vd[c]);
        }
      }

      gkyl_bc_basic_gyrokinetic_release(bc_ho);
      gkyl_bc_basic_gyrokinetic_release(bc_dev);
      gkyl_array_release(f_ho);
      gkyl_array_release(f_dev);
      gkyl_array_release(f_dev_ho);
      gkyl_array_release(buf_ho);
      gkyl_array_release(buf_dev);
    }
  }

  // --- Conf-space 3x ser p1 FIELD_BOUNDARY_VALUE test ---
  int ccells[] = {3, 3, 3};
  int cghost[] = {1, 1, 1};
  double clo[] = {0.0, 0.0, 0.0}, cup[] = {1.0, 1.0, 1.0};
  struct gkyl_rect_grid cgrid;
  gkyl_rect_grid_init(&cgrid, 3, clo, cup, ccells);
  struct gkyl_range clocal, clocal_ext;
  gkyl_create_grid_ranges(&cgrid, cghost, &clocal_ext, &clocal);

  struct gkyl_basis cbasis_ho;
  gkyl_cart_modal_serendip(&cbasis_ho, 3, 1);
  struct gkyl_basis *cbasis_dev = gkyl_cart_modal_serendip_cu_dev_new(3, 1);
  int cnc = cbasis_ho.num_basis;

  for (int dir = 0; dir < 3; dir++) {
    for (int e = 0; e < 2; e++) {
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edges[e], &clocal_ext, cghost);

      struct gkyl_array *c_ho = gkyl_array_new(GKYL_DOUBLE, cnc, clocal_ext.volume);
      for (long i = 0; i < clocal_ext.volume; i++) {
        double *v = gkyl_array_fetch(c_ho, i);
        for (int c = 0; c < cnc; c++) {
          v[c] = cos(0.21 * (double)(i + 1) + 0.53 * (double)(c + 1));
        }
      }
      struct gkyl_array *c_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, cnc, clocal_ext.volume);
      struct gkyl_array *c_dev_ho = gkyl_array_new(GKYL_DOUBLE, cnc, clocal_ext.volume);
      struct gkyl_array *buf_ho = gkyl_array_new(GKYL_DOUBLE, cnc, skin_r.volume);
      struct gkyl_array *buf_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, cnc, skin_r.volume);
      gkyl_array_copy(c_dev, c_ho);

      struct gkyl_bc_basic_gyrokinetic *bc_ho = gkyl_bc_basic_gyrokinetic_new(
        dir, edges[e], GKYL_BC_GK_FIELD_BOUNDARY_VALUE, &cbasis_ho, &skin_r, &ghost_r, cnc, 3, false
      );
      struct gkyl_bc_basic_gyrokinetic *bc_dev = gkyl_bc_basic_gyrokinetic_new(
        dir, edges[e], GKYL_BC_GK_FIELD_BOUNDARY_VALUE, cbasis_dev, &skin_r, &ghost_r, cnc, 3, true
      );

      gkyl_bc_basic_gyrokinetic_advance(bc_ho, buf_ho, c_ho);
      gkyl_bc_basic_gyrokinetic_advance(bc_dev, buf_dev, c_dev);
      gkyl_array_copy(c_dev_ho, c_dev);

      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        long gidx = gkyl_range_idx(&ghost_r, iter.idx);
        const double *vh = gkyl_array_cfetch(c_ho, gidx);
        const double *vd = gkyl_array_cfetch(c_dev_ho, gidx);
        for (int c = 0; c < cnc; c++) {
          TEST_CHECK(gkyl_compare(vh[c], vd[c], 1e-13));
        }
      }

      gkyl_bc_basic_gyrokinetic_release(bc_ho);
      gkyl_bc_basic_gyrokinetic_release(bc_dev);
      gkyl_array_release(c_ho);
      gkyl_array_release(c_dev);
      gkyl_array_release(c_dev_ho);
      gkyl_array_release(buf_ho);
      gkyl_array_release(buf_dev);
    }
  }

  gkyl_array_release(f_init);
  gkyl_cart_modal_basis_release_cu(pbasis_dev);
  gkyl_cart_modal_basis_release_cu(cbasis_dev);

  cudaDeviceSynchronize();
  cudaDeviceGetLimit(&stack_after, cudaLimitStackSize);
  TEST_CHECK(stack_after == stack_before);
  TEST_MSG(
    "cudaLimitStackSize: %zu B before bc_basic_gk 3x2v, %zu B after", stack_before, stack_after
  );
}
#endif

TEST_LIST = {
  {"bc_basic_ctor", test_bc_basic_ctor},
  {"bc_basic_copy_lower", test_bc_basic_copy_lower},
  {"bc_basic_copy_upper", test_bc_basic_copy_upper},
  {"bc_basic_ctor_upper_reflect", test_bc_basic_ctor_upper_reflect},
#ifdef GKYL_HAVE_CUDA
  {"bc_basic_gk_3x2v_stack_dev", test_bc_basic_gk_3x2v_stack_dev},
#endif
  {NULL, NULL}
};
