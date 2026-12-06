// Test the workspace shared by twist-shift updaters (gkyl_twistshift_dg_ws): updaters
// using it give the same result as updaters owning their matrices, whatever the order
// they are created, advanced and released in, also when the shared buffers grow after
// a first use; and updaters with the same twist-shift inputs share their subcell
// integral matrices while the others do not.
#include <acutest.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_twistshift_dg.h>
#include <gkyl_twistshift_dg_priv.h>

void gkyl_twistshift_dg_choose_kernels(
  struct gkyl_basis basis, int cdim, int shift_poly_order, struct gkyl_twistshift_dg_kernels *kers
);

static void
shift_lin(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = 0.35 + 0.2 * xn[0];
}

static void
shift_quad(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = -0.4 + 0.1 * xn[0] * xn[0];
}

// A 3x2v phase-space setup with a given velocity grid, its donor field and updater
// inputs (shift in y, varying in x, applied in z).
struct ts_case {
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext, update_r;
  int ghost[5];
  struct gkyl_array *fdo, *ftar; // on the host or the device
};

static void
ts_case_init(struct ts_case *tc, const int *vcells, double vmax, bool use_gpu)
{
  double lower[] = {-2.0, -1.5, -3.0, -vmax, 0.0}, upper[] = {2.0, 1.5, 3.0, vmax, 0.5 * vmax};
  int cells[] = {6, 5, 3, vcells[0], vcells[1]};
  gkyl_rect_grid_init(&tc->grid, 5, lower, upper, cells);
  gkyl_cart_modal_gkhybrid(&tc->basis, 3, 2);
  int ghost[] = {1, 1, 1, 0, 0};
  for (int d = 0; d < 5; ++d) {
    tc->ghost[d] = ghost[d];
  }
  gkyl_create_grid_ranges(&tc->grid, ghost, &tc->local_ext, &tc->local);

  int lo[5], up[5];
  for (int d = 0; d < 5; ++d) {
    lo[d] = tc->local.lower[d];
    up[d] = tc->local.upper[d];
  }
  lo[2] -= ghost[2];
  up[2] += ghost[2];
  gkyl_sub_range_init(&tc->update_r, &tc->local_ext, lo, up);

  struct gkyl_array *f_ho = gkyl_array_new(GKYL_DOUBLE, tc->basis.num_basis, tc->local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &tc->local_ext); // the donor may be in the ghost cells
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&tc->local_ext, iter.idx);
    double *f = gkyl_array_fetch(f_ho, loc);
    for (int k = 0; k < tc->basis.num_basis; ++k) {
      f[k] = sin(0.37 * loc + 1.3 * k) / (1.0 + k);
    }
  }
  tc->fdo = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, f_ho->ncomp, f_ho->size) :
                      gkyl_array_new(GKYL_DOUBLE, f_ho->ncomp, f_ho->size);
  tc->ftar = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, f_ho->ncomp, f_ho->size) :
                       gkyl_array_new(GKYL_DOUBLE, f_ho->ncomp, f_ho->size);
  gkyl_array_copy(tc->fdo, f_ho);
  gkyl_array_release(f_ho);
}

static void
ts_case_release(struct ts_case *tc)
{
  gkyl_array_release(tc->fdo);
  gkyl_array_release(tc->ftar);
}

static struct gkyl_twistshift_dg *
ts_new(
  struct ts_case *tc, enum gkyl_edge_loc edge, evalf_t shift, gkyl_twistshift_dg_ws *ws,
  bool use_gpu
)
{
  struct gkyl_twistshift_dg_inp inp = {
    .bc_dir = 2,
    .shift_dir = 1,
    .shear_dir = 0,
    .edge = edge,
    .cdim = 3,
    .bcdir_ext_update_r = &tc->update_r,
    .num_ghost = tc->ghost,
    .basis = &tc->basis,
    .grid = &tc->grid,
    .shift_func = shift,
    .use_gpu = use_gpu,
    .workspace = ws,
  };
  return gkyl_twistshift_dg_inew(&inp);
}

// Advance up and return a host copy of the target.
static struct gkyl_array *
ts_apply(struct gkyl_twistshift_dg *up, struct ts_case *tc)
{
  gkyl_array_clear(tc->ftar, 0.0);
  gkyl_twistshift_dg_advance(up, tc->fdo, tc->ftar);
  struct gkyl_array *out = gkyl_array_new(GKYL_DOUBLE, tc->ftar->ncomp, tc->ftar->size);
  gkyl_array_copy(out, tc->ftar);
  return out;
}

static bool
ts_same(const struct gkyl_array *a, const struct gkyl_array *b)
{
  const double *da = a->data, *db = b->data;
  bool nonzero = false, same = a->size == b->size && a->ncomp == b->ncomp;
  for (long i = 0; same && i < a->size * a->ncomp; ++i) {
    same = da[i] == db[i];
    nonzero = nonzero || da[i] != 0.0;
  }
  return same && nonzero;
}

static void
test_ws(bool use_gpu, int release_order)
{
  struct ts_case ca, cb, cc;
  ts_case_init(&ca, (int[]){4, 2}, 2.0, use_gpu); // smallest velocity grid
  ts_case_init(&cb, (int[]){6, 3}, 3.0, use_gpu); // larger, other extents
  ts_case_init(&cc, (int[]){8, 4}, 1.0, use_gpu); // largest, created after first use

  // References owning their matrices.
  struct gkyl_twistshift_dg *ref_a_lo = ts_new(&ca, GKYL_LOWER_EDGE, shift_lin, 0, use_gpu);
  struct gkyl_twistshift_dg *ref_a_up = ts_new(&ca, GKYL_UPPER_EDGE, shift_quad, 0, use_gpu);
  struct gkyl_twistshift_dg *ref_b_lo = ts_new(&cb, GKYL_LOWER_EDGE, shift_lin, 0, use_gpu);
  struct gkyl_twistshift_dg *ref_c_lo = ts_new(&cc, GKYL_LOWER_EDGE, shift_lin, 0, use_gpu);
  struct gkyl_array *r_a_lo = ts_apply(ref_a_lo, &ca), *r_a_up = ts_apply(ref_a_up, &ca);
  struct gkyl_array *r_b_lo = ts_apply(ref_b_lo, &cb), *r_c_lo = ts_apply(ref_c_lo, &cc);

  gkyl_twistshift_dg_ws *ws = gkyl_twistshift_dg_ws_new(use_gpu);
  struct gkyl_twistshift_dg *a_lo = ts_new(&ca, GKYL_LOWER_EDGE, shift_lin, ws, use_gpu);
  struct gkyl_twistshift_dg *a_up = ts_new(&ca, GKYL_UPPER_EDGE, shift_quad, ws, use_gpu);
  struct gkyl_twistshift_dg *b_lo = ts_new(&cb, GKYL_LOWER_EDGE, shift_lin, ws, use_gpu);

  // Same twist-shift inputs (only the velocity grid differs): shared matrices.
  TEST_CHECK(gkyl_twistshift_dg_shares_mats(a_lo, b_lo));
  TEST_CHECK(!gkyl_twistshift_dg_shares_mats(a_lo, a_up));
  TEST_CHECK(gkyl_twistshift_dg_ws_num_shared_mats(ws) == 2);
  TEST_CHECK(gkyl_twistshift_dg_ws_capacity(ws) == 0); // nothing bound before first use

  struct gkyl_array *w_b_lo = ts_apply(b_lo, &cb);
  size_t cap_b = gkyl_twistshift_dg_ws_capacity(ws);
  struct gkyl_array *w_a_lo = ts_apply(a_lo, &ca);
  struct gkyl_array *w_a_up = ts_apply(a_up, &ca);
  TEST_CHECK(gkyl_twistshift_dg_ws_capacity(ws) == cap_b); // sized for the largest
  TEST_CHECK(ts_same(w_a_lo, r_a_lo));
  TEST_CHECK(ts_same(w_a_up, r_a_up));
  TEST_CHECK(ts_same(w_b_lo, r_b_lo));

  // A larger updater created after the first use grows the buffers; the others rebind.
  struct gkyl_twistshift_dg *c_lo = ts_new(&cc, GKYL_LOWER_EDGE, shift_lin, ws, use_gpu);
  TEST_CHECK(gkyl_twistshift_dg_shares_mats(a_lo, c_lo));
  struct gkyl_array *w_c_lo = ts_apply(c_lo, &cc);
  TEST_CHECK(gkyl_twistshift_dg_ws_capacity(ws) > cap_b);
  struct gkyl_array *w_a_lo2 = ts_apply(a_lo, &ca);
  struct gkyl_array *w_b_lo2 = ts_apply(b_lo, &cb);
  TEST_CHECK(ts_same(w_c_lo, r_c_lo));
  TEST_CHECK(ts_same(w_a_lo2, r_a_lo));
  TEST_CHECK(ts_same(w_b_lo2, r_b_lo));

  // Release in different orders: the workspace first or last, updaters interleaved.
  struct gkyl_twistshift_dg *ups[] = {a_lo, a_up, b_lo, c_lo};
  if (release_order == 0) {
    gkyl_twistshift_dg_ws_release(ws);
    for (int i = 0; i < 4; ++i) {
      gkyl_twistshift_dg_release(ups[i]);
    }
  } else {
    for (int i = 3; i >= 0; --i) {
      gkyl_twistshift_dg_release(ups[(i + release_order) % 4]);
    }
    gkyl_twistshift_dg_ws_release(ws);
  }

  struct gkyl_array *arrs[] = {r_a_lo, r_a_up, r_b_lo, r_c_lo,  w_a_lo,
                               w_a_up, w_b_lo, w_c_lo, w_a_lo2, w_b_lo2};
  for (int i = 0; i < 10; ++i) {
    gkyl_array_release(arrs[i]);
  }
  gkyl_twistshift_dg_release(ref_a_lo);
  gkyl_twistshift_dg_release(ref_a_up);
  gkyl_twistshift_dg_release(ref_b_lo);
  gkyl_twistshift_dg_release(ref_c_lo);
  ts_case_release(&ca);
  ts_case_release(&cb);
  ts_case_release(&cc);
}

static void
test_ws_ho(void)
{
  for (int order = 0; order < 3; ++order) {
    test_ws(false, order);
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_ws_dev(void)
{
  for (int order = 0; order < 3; ++order) {
    test_ws(true, order);
  }
}
#endif

// Reject 32-mode 3x2v p=1 serendipity inputs unconditionally (including -DNDEBUG builds)
// instead of selecting 48-mode gkhybrid kernels.
static void
test_reject_serendip_3x2v_p1(void)
{
  struct gkyl_basis hyb_basis;
  gkyl_cart_modal_gkhybrid(&hyb_basis, 3, 2);
  struct gkyl_twistshift_dg_kernels hyb_kers = {0};
  gkyl_twistshift_dg_choose_kernels(hyb_basis, 3, 1, &hyb_kers);
  TEST_CHECK(hyb_kers.fullcell != NULL);

  struct gkyl_basis ser_basis;
  gkyl_cart_modal_serendip(&ser_basis, 5, 1);
  fflush(NULL);
  pid_t pid = fork();
  TEST_CHECK(pid >= 0);
  if (pid == 0) {
    struct gkyl_twistshift_dg_kernels ser_kers = {0};
    if (freopen("/dev/null", "w", stderr) == NULL) {
      _exit(99);
    }
    gkyl_twistshift_dg_choose_kernels(ser_basis, 3, 1, &ser_kers);
    _exit(0);
  }
  int status = 0;
  TEST_CHECK(waitpid(pid, &status, 0) == pid);
  TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
}

TEST_LIST = {
  {"twistshift_dg_ws_ho", test_ws_ho},
  {"reject_serendip_3x2v_p1", test_reject_serendip_3x2v_p1},
#ifdef GKYL_HAVE_CUDA
  {"twistshift_dg_ws_dev", test_ws_dev},
#endif
  {NULL, NULL}
};
