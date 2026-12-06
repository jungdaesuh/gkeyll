// Wave 6 unit tests: non-RDC fast paths for the SR-vars, GR-Maxwell, and canonical-PB fluid
// variable updaters.
//
// The GPU-specific checks (activation predicates, GPU-vs-CPU parity, and empty-range no-ops on
// the fast entry points) are compiled only when GKYL_HAVE_CUDA is defined, i.e. when this file is
// built with nvcc. A plain gcc build compiles the CPU-only smoke checks below and links with zero
// CUDA-only symbols.
//
// The CPU updaters call the same canonical generated kernels that the fast translation units embed
// in a private namespace, so GPU-vs-CPU agreement at rel_l2 < 1e-12 verifies that the fast kernels
// reproduce the canonical math and the cell/ghost indexing exactly.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_canonical_pb_fluid_vars.h>
#include <gkyl_dg_calc_canonical_pb_fluid_vars_priv.h>
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_dg_calc_sr_vars_priv.h>
#include <gkyl_dg_gr_maxwell_conf_flux_surf.h>
#include <gkyl_dg_gr_maxwell_conf_flux_surf_priv.h>
#include <gkyl_dg_gr_maxwell_current_deposition.h>
#include <gkyl_dg_gr_maxwell_current_deposition_priv.h>
#include <gkyl_dg_gr_maxwell_divide_Jc.h>
#include <gkyl_dg_gr_maxwell_divide_Jc_priv.h>
#include <gkyl_dg_gr_maxwell_geom_source.h>
#include <gkyl_dg_gr_maxwell_geom_source_priv.h>
#include <gkyl_dg_gr_maxwell_lorentz_conf.h>
#include <gkyl_dg_gr_maxwell_lorentz_conf_priv.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_canonical_pb_fluid.h>

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
      return 1;                                                                      \
    }                                                                                \
  } while (0)

#define CHECK_MSG(cond, ...)                                                         \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                           \
      fprintf(stderr, __VA_ARGS__);                                                  \
      fprintf(stderr, "\n");                                                         \
      return 1;                                                                      \
    }                                                                                \
  } while (0)

// Relative L2 difference over a range. Compares every component of every cell.
static double
rel_l2_rng(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *rng)
{
  double err = 0.0, norm = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(rng, iter.idx);
    const double *pa = (const double *)gkyl_array_cfetch(a, idx);
    const double *pb = (const double *)gkyl_array_cfetch(b, idx);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      err += d * d;
      norm += pb[k] * pb[k];
    }
  }
  return norm > 0.0 ? sqrt(err / norm) : sqrt(err);
}

// Allocate an array; on CUDA builds `use_gpu` selects device storage.
static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
#ifdef GKYL_HAVE_CUDA
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
#else
  (void)use_gpu;
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
#endif
}

// Deterministic non-trivial fill: bias plus a few low-frequency modal oscillations. Values are
// chosen so quantities a kernel divides by or takes the square root of stay away from zero.
static struct gkyl_array *
mkarr_fill(bool use_gpu, long nc, long size, double bias, double amp, unsigned seed)
{
  struct gkyl_array *h = gkyl_array_new(GKYL_DOUBLE, nc, size);
  double *d = (double *)h->data;
  for (long i = 0; i < size; ++i) {
    for (long k = 0; k < nc; ++k) {
      const double n = (double)((i * 131 + k * 17 + (long)seed * 7) % 23) / 22.0;
      d[i * nc + k] = bias + amp * (2.0 * n - 1.0);
    }
  }
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    struct gkyl_array *dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
    gkyl_array_copy(dev, h);
    gkyl_array_release(h);
    return dev;
  }
#endif
  return h;
}

// Host copy of an array of either storage class.
static struct gkyl_array *
host_copy(const struct gkyl_array *a)
{
  struct gkyl_array *h = gkyl_array_new(GKYL_DOUBLE, a->ncomp, a->size);
  gkyl_array_copy(h, a);
  return h;
}

// Zero-volume range with the given dimensionality.
static void
make_empty_range(struct gkyl_range *r, int ndim)
{
  int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    lo[d] = 0;
    up[d] = -1;
  }
  gkyl_range_init(r, ndim, lo, up);
}

// True when every entry of the host view of A equals SENTINEL.
static int
all_equal(const struct gkyl_array *a, double sentinel)
{
  const double *d = (const double *)a->data;
  for (size_t i = 0; i < a->size * a->ncomp; ++i) {
    if (d[i] != sentinel) {
      return 0;
    }
  }
  return 1;
}

// ---------------------------------------------------------------------------------------------
// CPU-only checks (compiled in every build).
// ---------------------------------------------------------------------------------------------

// Empty configuration-space range must leave the divide-Jc output untouched.
static int
check_cpu_divide_Jc_empty(void)
{
  struct gkyl_rect_grid grid;
  double lo[] = {0.0, 0.0}, up[] = {1.0, 1.0};
  int cells[] = {2, 2};
  gkyl_rect_grid_init(&grid, 2, lo, up, cells);

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);

  struct gkyl_range local, local_ext, empty;
  int ghost[] = {1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  make_empty_range(&empty, 2);

  long vol = local_ext.volume;
  struct gkyl_array *with_J = mkarr_fill(false, 8 * basis.num_basis, vol, 1.0, 0.2, 3);
  struct gkyl_array *no_J = mkarr(false, 8 * basis.num_basis, vol);
  double *d = (double *)no_J->data;
  for (size_t i = 0; i < no_J->size * no_J->ncomp; ++i) {
    d[i] = 42.0;
  }

  gkyl_dg_gr_maxwell_divide_Jc(&basis, &empty, NULL, with_J, no_J, false);
  CHECK(all_equal(no_J, 42.0));

  gkyl_array_release(with_J);
  gkyl_array_release(no_J);
  return 0;
}

// Empty configuration-space range must leave the canonical-PB alpha surface untouched.
static int
check_cpu_pb_alpha_empty(void)
{
  struct gkyl_rect_grid grid;
  double lo[] = {0.0, 0.0}, hi[] = {1.0, 1.0};
  int cells[] = {2, 2};
  gkyl_rect_grid_init(&grid, 2, lo, hi, cells);

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);

  struct gkyl_range local, local_ext, empty;
  int ghost[] = {1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  make_empty_range(&empty, 2);

  struct gkyl_wv_eqn *wv_eqn = gkyl_wv_can_pb_hasegawa_mima_new();
  struct gkyl_dg_calc_canonical_pb_fluid_vars *up = gkyl_dg_calc_canonical_pb_fluid_vars_new(
    &grid, &basis, &local, &local_ext, wv_eqn, false
  );

  long vol = local_ext.volume;
  long ns = (long)(basis.poly_order + 1);
  struct gkyl_array *phi = mkarr_fill(false, basis.num_basis, vol, 0.5, 0.1, 5);
  struct gkyl_array *alpha = mkarr(false, 2 * 8 * ns, vol);
  struct gkyl_array *sgn = mkarr(false, 2 * 8 * ns, vol);
  struct gkyl_array *csa = mkarr(false, 2, vol);
  double *d = (double *)alpha->data;
  for (size_t i = 0; i < alpha->size * alpha->ncomp; ++i) {
    d[i] = 7.0;
  }

  gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf(up, &empty, &local_ext, phi, alpha, sgn, csa);
  CHECK(all_equal(alpha, 7.0));

  gkyl_array_release(phi);
  gkyl_array_release(alpha);
  gkyl_array_release(sgn);
  gkyl_array_release(csa);
  gkyl_dg_calc_canonical_pb_fluid_vars_release(up);
  gkyl_wv_eqn_release(wv_eqn);
  return 0;
}

#ifdef GKYL_HAVE_CUDA

// ---------------------------------------------------------------------------------------------
// Activation predicates.
// ---------------------------------------------------------------------------------------------

static int
check_predicates(void)
{
  const enum gkyl_basis_type ser = GKYL_BASIS_MODAL_SERENDIPITY;
  const enum gkyl_basis_type ten = GKYL_BASIS_MODAL_TENSOR;

  // GR Maxwell: every module supports serendipity p=1,2 in its registered (cdim, vdim) shapes.
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ser, 1, 1, 1));
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ser, 1, 2, 2));
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ser, 1, 3, 2));
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ser, 2, 2, 1));
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ser, 2, 3, 2));
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ser, 3, 3, 1));
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ten, 1, 1, 1)); // tensor p1 shares the ser p1 kernels
  CHECK(gkyl_dg_gr_maxwell_has_fast_cu(ten, 2, 3, 1));
  // Negative cases.
  CHECK(!gkyl_dg_gr_maxwell_has_fast_cu(ser, 3, 3, 2)); // canonical 3x3v p2 frame > 4 KiB
  CHECK(!gkyl_dg_gr_maxwell_has_fast_cu(ten, 2, 2, 2)); // tensor p2 is not covered
  CHECK(!gkyl_dg_gr_maxwell_has_fast_cu(ser, 1, 1, 3));
  CHECK(!gkyl_dg_gr_maxwell_has_fast_cu(ser, 0, 1, 1));
  CHECK(!gkyl_dg_gr_maxwell_has_fast_cu(ser, 2, 1, 1)); // 2x1v has no GR kernel
  CHECK(!gkyl_dg_gr_maxwell_lorentz_conf_has_fast_cu(ser, 3, 3, 2));
  CHECK(gkyl_dg_gr_maxwell_current_deposition_has_fast_cu(ser, 3, 3, 2));
  CHECK(gkyl_dg_gr_maxwell_geom_source_has_fast_cu(ser, 3, 2));
  CHECK(gkyl_dg_gr_maxwell_conf_flux_surf_has_fast_cu(ser, 3, 2));
  CHECK(gkyl_dg_gr_maxwell_divide_Jc_has_fast_cu(ser, 1, 1));
  CHECK(!gkyl_dg_gr_maxwell_geom_source_has_fast_cu(ten, 1, 2));
  CHECK(!gkyl_dg_gr_maxwell_conf_flux_surf_has_fast_cu(ser, 4, 1));

  // SR vars: serendipity p=1,2 for 1x1v..2x3v and 3x3v p1 only.
  CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 1, 1, 1));
  CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 1, 1, 2));
  CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 1, 3, 2));
  CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 2, 1, 2));
  CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 2, 3, 2));
  CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 3, 3, 1));
  CHECK(!gkyl_dg_calc_sr_vars_has_fast_cu(ser, 3, 3, 2));
  CHECK(!gkyl_dg_calc_sr_vars_has_fast_cu(ser, 1, 1, 3));
  CHECK(!gkyl_dg_calc_sr_vars_has_fast_cu(ten, 1, 1, 2));
  CHECK(!gkyl_dg_calc_sr_vars_has_fast_cu(ser, 3, 1, 1));

  // Canonical PB fluid vars: 2x serendipity p=1,2 (tensor p1 shares the ser p1 kernels).
  CHECK(gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(ser, 2, 1));
  CHECK(gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(ser, 2, 2));
  CHECK(gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(ten, 2, 1));
  CHECK(!gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(ten, 2, 2));
  CHECK(!gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(ser, 1, 1));
  CHECK(!gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(ser, 3, 1));
  CHECK(!gkyl_dg_calc_canonical_pb_fluid_vars_has_fast_cu(ser, 2, 3));
  return 0;
}

// ---------------------------------------------------------------------------------------------
// GR-Maxwell CPU/GPU parity fixtures.
// ---------------------------------------------------------------------------------------------

struct gr_eval_ctx {
  int cdim, vdim;
};

static void
gr_eval_lapse(double t, const double *xn, double *out, void *ctx)
{
  (void)t;
  (void)ctx;
  out[0] = 1.0 + 0.05 * xn[0];
}

static void
gr_eval_shift(double t, const double *xn, double *out, void *ctx)
{
  (void)t;
  (void)ctx;
  out[0] = 0.02 * xn[0];
  out[1] = 0.0;
  out[2] = 0.0;
}

static void
gr_eval_h_ij(double t, const double *xn, double *out, void *ctx)
{
  (void)t;
  struct gr_eval_ctx *ec = (struct gr_eval_ctx *)ctx;
  const int cdim = ec->cdim;
  out[0] = 1.0 + 0.04 * xn[0]; // h_xx
  out[1] = 0.01 * xn[0]; // h_xy
  out[2] = 0.0; // h_xz
  out[3] = 1.0 + (cdim > 1 ? 0.03 * xn[1 % cdim] : 0.0); // h_yy
  out[4] = 0.0; // h_yz
  out[5] = 1.0 + (cdim > 2 ? 0.02 * xn[2 % cdim] : 0.0); // h_zz
}

static void
gr_eval_h_ij_inv(double t, const double *xn, double *out, void *ctx)
{
  (void)t;
  struct gr_eval_ctx *ec = (struct gr_eval_ctx *)ctx;
  const int cdim = ec->cdim;
  out[0] = 1.0 - 0.04 * xn[0];
  out[1] = -0.01 * xn[0];
  out[2] = 0.0;
  out[3] = 1.0 - (cdim > 1 ? 0.03 * xn[1 % cdim] : 0.0);
  out[4] = 0.0;
  out[5] = 1.0 - (cdim > 2 ? 0.02 * xn[2 % cdim] : 0.0);
}

static void
gr_eval_det_h(double t, const double *xn, double *out, void *ctx)
{
  (void)t;
  (void)ctx;
  out[0] = 1.0 + 0.03 * xn[0];
}

static void
gr_eval_geom_factor(double t, const double *xn, double *out, void *ctx)
{
  (void)t;
  (void)ctx;
  out[0] = 0.05 * xn[0];
  out[1] = 0.0;
  out[2] = 0.0;
}

static void
gr_eval_vierb(double t, const double *xn, double *out, void *ctx)
{
  (void)t;
  struct gr_eval_ctx *ec = (struct gr_eval_ctx *)ctx;
  for (int i = 0; i < ec->vdim; ++i) {
    for (int j = 0; j < ec->vdim; ++j) {
      out[i * ec->vdim + j] = (i == j ? 1.0 : 0.0) + 0.02 * xn[0];
    }
  }
}

struct gr_node_handle {
  struct gkyl_surf_and_vol_node_arrays *backing;
  struct gkyl_surf_and_vol_node_arrays *dev;
};

struct gr_ctx {
  int cdim, vdim, poly;
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  struct gkyl_vlasov_position_map *pos_map;
  struct gr_node_handle lapse, shift, h_ij, h_ij_inv, det_h, vierb_cov, vierb_con;
};

static struct gr_node_handle
gr_make_nodes(
  struct gkyl_rect_grid *grid, struct gkyl_basis *basis, int nvals, int poly, evalf_t eval,
  void *ctx, const struct gkyl_range *rng, bool use_gpu
)
{
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *proj =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_new(grid, basis, nvals, poly, eval, ctx);
  struct gkyl_surf_and_vol_node_arrays *backing =
    gkyl_surf_and_vol_node_arrays_new(proj, rng->volume, use_gpu);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(proj, 0.0, rng, backing);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(proj);
  struct gr_node_handle h = {
    .backing = backing,
    .dev = use_gpu ? gkyl_surf_and_vol_node_copy_to_device(backing, grid->ndim) : backing,
  };
  return h;
}

static void
gr_free_nodes(struct gr_node_handle h)
{
  if (h.dev && h.dev != h.backing) {
    gkyl_surf_and_vol_node_arrays_release(h.dev);
  }
  if (h.backing) {
    gkyl_surf_and_vol_node_arrays_release(h.backing);
  }
}

static void
gr_ctx_init(
  struct gr_ctx *c, int cdim, int vdim, int poly, enum gkyl_basis_type b_type, bool use_gpu
)
{
  memset(c, 0, sizeof(*c));
  c->cdim = cdim;
  c->vdim = vdim;
  c->poly = poly;

  double lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lo[d] = 0.1 + 0.05 * d;
    up[d] = lo[d] + 0.4;
    cells[d] = 2;
    ghost[d] = 1;
  }
  gkyl_rect_grid_init(&c->grid, cdim, lo, up, cells);
  if (b_type == GKYL_BASIS_MODAL_TENSOR) {
    gkyl_cart_modal_tensor(&c->basis, cdim, poly);
  } else {
    gkyl_cart_modal_serendip(&c->basis, cdim, poly);
  }
  gkyl_create_grid_ranges(&c->grid, ghost, &c->local_ext, &c->local);

  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM];
  memset(inp_pmap, 0, sizeof(inp_pmap));
  c->pos_map = gkyl_vlasov_position_map_new(
    &c->grid, &c->local, &c->local_ext, &c->basis, inp_pmap, use_gpu
  );

  struct gr_eval_ctx ec = {.cdim = cdim, .vdim = vdim};
  c->lapse = gr_make_nodes(
    &c->grid, &c->basis, 1, poly, gr_eval_lapse, &ec, &c->local_ext, use_gpu
  );
  c->shift = gr_make_nodes(
    &c->grid, &c->basis, 3, poly, gr_eval_shift, &ec, &c->local_ext, use_gpu
  );
  c->h_ij = gr_make_nodes(
    &c->grid, &c->basis, 6, poly, gr_eval_h_ij, &ec, &c->local_ext, use_gpu
  );
  c->h_ij_inv = gr_make_nodes(
    &c->grid, &c->basis, 6, poly, gr_eval_h_ij_inv, &ec, &c->local_ext, use_gpu
  );
  c->det_h = gr_make_nodes(
    &c->grid, &c->basis, 1, poly, gr_eval_det_h, &ec, &c->local_ext, use_gpu
  );
  c->vierb_cov = gr_make_nodes(
    &c->grid, &c->basis, vdim * vdim, poly, gr_eval_vierb, &ec, &c->local_ext, use_gpu
  );
  c->vierb_con = gr_make_nodes(
    &c->grid, &c->basis, vdim * vdim, poly, gr_eval_vierb, &ec, &c->local_ext, use_gpu
  );
}

static void
gr_ctx_free(struct gr_ctx *c)
{
  gr_free_nodes(c->lapse);
  gr_free_nodes(c->shift);
  gr_free_nodes(c->h_ij);
  gr_free_nodes(c->h_ij_inv);
  gr_free_nodes(c->det_h);
  gr_free_nodes(c->vierb_cov);
  gr_free_nodes(c->vierb_con);
  gkyl_vlasov_position_map_release(c->pos_map);
}

// Compare the two host outputs, reporting the configuration on mismatch.
#define GR_PARITY(TAG, OUT_CPU, OUT_GPU, RNG)                                        \
  do {                                                                               \
    struct gkyl_array *out_ho = host_copy(OUT_GPU);                                  \
    double err = rel_l2_rng(out_ho, OUT_CPU, RNG);                                   \
    CHECK_MSG(err < 1e-12, "%s: rel_l2 %.3e", TAG, err);                             \
    gkyl_array_release(out_ho);                                                      \
  } while (0)

// GR-Maxwell parity per module and configuration.
static int
test_gr_lorentz(int cdim, int vdim, int poly, enum gkyl_basis_type b_type)
{
  struct gr_ctx cpu, gpu;
  gr_ctx_init(&cpu, cdim, vdim, poly, b_type, false);
  gr_ctx_init(&gpu, cdim, vdim, poly, b_type, true);
  const long vol = cpu.local_ext.volume;
  const long nb = cpu.basis.num_basis;
  struct gkyl_array *field_cpu = mkarr_fill(false, 8 * nb, vol, 0.4, 0.1, 21);
  struct gkyl_array *field_gpu = mkarr_fill(true, 8 * nb, vol, 0.4, 0.1, 21);
  struct gkyl_array *qmem_cpu = mkarr_fill(false, 6 * nb, vol, 0.3, 0.05, 22);
  struct gkyl_array *qmem_gpu = mkarr_fill(true, 6 * nb, vol, 0.3, 0.05, 22);

  struct gkyl_dg_gr_maxwell_lorentz_conf_inp inp;
  memset(&inp, 0, sizeof(inp));
  inp.conf_grid = &cpu.grid;
  inp.conf_basis = &cpu.basis;
  inp.pos_map = cpu.pos_map;
  inp.vdim = vdim;
  inp.qbym = 1.3;
  inp.chi = 2.0;
  inp.gamma = 1.7;
  inp.use_gpu = false;
  struct gkyl_dg_gr_maxwell_lorentz_conf *up_cpu = gkyl_dg_gr_maxwell_lorentz_conf_inew(&inp);
  gkyl_dg_gr_maxwell_lorentz_conf_advance(
    up_cpu, &cpu.local, cpu.lapse.dev, cpu.shift.dev, cpu.h_ij.dev, cpu.h_ij_inv.dev,
    cpu.det_h.dev, cpu.vierb_cov.dev, cpu.vierb_con.dev, field_cpu, qmem_cpu
  );

  inp.conf_grid = &gpu.grid;
  inp.conf_basis = &gpu.basis;
  inp.pos_map = gpu.pos_map;
  inp.use_gpu = true;
  struct gkyl_dg_gr_maxwell_lorentz_conf *up_gpu = gkyl_dg_gr_maxwell_lorentz_conf_inew(&inp);
  gkyl_dg_gr_maxwell_lorentz_conf_advance_cu(
    up_gpu, &gpu.local, gpu.lapse.dev, gpu.shift.dev, gpu.h_ij.dev, gpu.h_ij_inv.dev,
    gpu.det_h.dev, gpu.vierb_cov.dev, gpu.vierb_con.dev, field_gpu, qmem_gpu
  );

  GR_PARITY("lorentz_conf", qmem_cpu, qmem_gpu, &cpu.local);

  gkyl_dg_gr_maxwell_lorentz_conf_release(up_cpu);
  gkyl_dg_gr_maxwell_lorentz_conf_release(up_gpu);
  gkyl_array_release(field_cpu);
  gkyl_array_release(field_gpu);
  gkyl_array_release(qmem_cpu);
  gkyl_array_release(qmem_gpu);
  gr_ctx_free(&cpu);
  gr_ctx_free(&gpu);
  return 0;
}

static int
test_gr_current_dep(int cdim, int vdim, int poly)
{
  struct gr_ctx cpu, gpu;
  gr_ctx_init(&cpu, cdim, vdim, poly, GKYL_BASIS_MODAL_SERENDIPITY, false);
  gr_ctx_init(&gpu, cdim, vdim, poly, GKYL_BASIS_MODAL_SERENDIPITY, true);

  const long vol = cpu.local_ext.volume;
  const long nb = cpu.basis.num_basis;
  struct gkyl_array *m0_cpu = mkarr_fill(false, nb, vol, 1.0, 0.1, 31);
  struct gkyl_array *m1_cpu = mkarr_fill(false, vdim * nb, vol, 0.1, 0.05, 32);
  struct gkyl_array *rhs_cpu = mkarr_fill(false, 8 * nb, vol, 0.2, 0.05, 33);
  struct gkyl_array *m0_gpu = mkarr_fill(true, nb, vol, 1.0, 0.1, 31);
  struct gkyl_array *m1_gpu = mkarr_fill(true, vdim * nb, vol, 0.1, 0.05, 32);
  struct gkyl_array *rhs_gpu = mkarr_fill(true, 8 * nb, vol, 0.2, 0.05, 33);

  struct gkyl_dg_gr_maxwell_current_deposition_inp inp;
  memset(&inp, 0, sizeof(inp));
  inp.conf_basis = &cpu.basis;
  inp.vdim = vdim;
  inp.use_gpu = false;
  struct gkyl_dg_gr_maxwell_current_deposition *up_cpu =
    gkyl_dg_gr_maxwell_current_deposition_inew(&inp);
  gkyl_dg_gr_maxwell_current_deposition_advance(
    up_cpu, &cpu.local, 1.7, cpu.lapse.dev, cpu.shift.dev, cpu.vierb_con.dev, m0_cpu, m1_cpu,
    rhs_cpu
  );

  inp.conf_basis = &gpu.basis;
  inp.use_gpu = true;
  struct gkyl_dg_gr_maxwell_current_deposition *up_gpu =
    gkyl_dg_gr_maxwell_current_deposition_inew(&inp);
  gkyl_dg_gr_maxwell_current_deposition_advance_cu(
    up_gpu, &gpu.local, 1.7, gpu.lapse.dev, gpu.shift.dev, gpu.vierb_con.dev, m0_gpu, m1_gpu,
    rhs_gpu
  );

  GR_PARITY("current_deposition", rhs_cpu, rhs_gpu, &cpu.local);

  gkyl_dg_gr_maxwell_current_deposition_release(up_cpu);
  gkyl_dg_gr_maxwell_current_deposition_release(up_gpu);
  gkyl_array_release(m0_cpu);
  gkyl_array_release(m1_cpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(m0_gpu);
  gkyl_array_release(m1_gpu);
  gkyl_array_release(rhs_gpu);
  gr_ctx_free(&cpu);
  gr_ctx_free(&gpu);
  return 0;
}

static int
test_gr_geom_source(int cdim, int poly)
{
  struct gr_ctx cpu, gpu;
  gr_ctx_init(&cpu, cdim, 1, poly, GKYL_BASIS_MODAL_SERENDIPITY, false);
  gr_ctx_init(&gpu, cdim, 1, poly, GKYL_BASIS_MODAL_SERENDIPITY, true);

  const long vol = cpu.local_ext.volume;
  const long nb = cpu.basis.num_basis;
  struct gr_eval_ctx ec = {.cdim = cdim, .vdim = 1};
  struct gr_node_handle geom_cpu = gr_make_nodes(
    &cpu.grid, &cpu.basis, 3, poly, gr_eval_geom_factor, &ec, &cpu.local_ext, false
  );
  struct gr_node_handle geom_gpu = gr_make_nodes(
    &gpu.grid, &gpu.basis, 3, poly, gr_eval_geom_factor, &ec, &gpu.local_ext, true
  );

  struct gkyl_array *field_cpu = mkarr_fill(false, 8 * nb, vol, 0.4, 0.1, 41);
  struct gkyl_array *rhs_cpu = mkarr_fill(false, 8 * nb, vol, 0.2, 0.05, 42);
  struct gkyl_array *field_gpu = mkarr_fill(true, 8 * nb, vol, 0.4, 0.1, 41);
  struct gkyl_array *rhs_gpu = mkarr_fill(true, 8 * nb, vol, 0.2, 0.05, 42);

  struct gkyl_dg_gr_maxwell_geom_source_inp inp;
  memset(&inp, 0, sizeof(inp));
  inp.conf_grid = &cpu.grid;
  inp.conf_basis = &cpu.basis;
  inp.field_id = GKYL_FIELD_GR_D_B;
  inp.chi = 2.0;
  inp.gamma = 1.7;
  inp.use_gpu = false;
  struct gkyl_dg_gr_maxwell_geom_source *up_cpu = gkyl_dg_gr_maxwell_geom_source_inew(&inp);
  gkyl_dg_gr_maxwell_geom_source_advance(up_cpu, &cpu.local, geom_cpu.dev, field_cpu, rhs_cpu);

  inp.conf_grid = &gpu.grid;
  inp.conf_basis = &gpu.basis;
  inp.use_gpu = true;
  struct gkyl_dg_gr_maxwell_geom_source *up_gpu = gkyl_dg_gr_maxwell_geom_source_inew(&inp);
  gkyl_dg_gr_maxwell_geom_source_advance_cu(up_gpu, &gpu.local, geom_gpu.dev, field_gpu, rhs_gpu);

  GR_PARITY("geom_source", rhs_cpu, rhs_gpu, &cpu.local);

  gkyl_dg_gr_maxwell_geom_source_release(up_cpu);
  gkyl_dg_gr_maxwell_geom_source_release(up_gpu);
  gkyl_array_release(field_cpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(field_gpu);
  gkyl_array_release(rhs_gpu);
  gr_free_nodes(geom_cpu);
  gr_free_nodes(geom_gpu);
  gr_ctx_free(&cpu);
  gr_ctx_free(&gpu);
  return 0;
}

static int
test_gr_conf_flux(int cdim, int poly)
{
  struct gr_ctx cpu, gpu;
  gr_ctx_init(&cpu, cdim, 1, poly, GKYL_BASIS_MODAL_SERENDIPITY, false);
  gr_ctx_init(&gpu, cdim, 1, poly, GKYL_BASIS_MODAL_SERENDIPITY, true);

  const long vol = cpu.local_ext.volume;
  const long nb = cpu.basis.num_basis;
  long nsurf = 1;
  for (int d = 0; d < cdim - 1; ++d) {
    nsurf *= poly + 1;
  }

  struct gkyl_array *field_cpu = mkarr_fill(false, 8 * nb, vol, 0.4, 0.1, 51);
  struct gkyl_array *noJ_cpu = mkarr_fill(false, 8 * nb, vol, 0.3, 0.1, 52);
  struct gkyl_array *cfl_cpu = mkarr(false, 1, vol);
  struct gkyl_array *flux_cpu = mkarr(false, cdim * 8 * nsurf, vol);
  gkyl_array_clear(cfl_cpu, 0.0);
  gkyl_array_clear(flux_cpu, 0.0);
  struct gkyl_array *field_gpu = mkarr_fill(true, 8 * nb, vol, 0.4, 0.1, 51);
  struct gkyl_array *noJ_gpu = mkarr_fill(true, 8 * nb, vol, 0.3, 0.1, 52);
  struct gkyl_array *cfl_gpu = mkarr(true, 1, vol);
  struct gkyl_array *flux_gpu = mkarr(true, cdim * 8 * nsurf, vol);
  gkyl_array_clear(cfl_gpu, 0.0);
  gkyl_array_clear(flux_gpu, 0.0);

  int theta_lo[GKYL_MAX_CDIM] = {0};
  int theta_up[GKYL_MAX_CDIM] = {0};
  struct gkyl_dg_gr_maxwell_conf_flux_surf_inp inp;
  memset(&inp, 0, sizeof(inp));
  inp.conf_grid = &cpu.grid;
  inp.conf_basis = &cpu.basis;
  inp.pos_map = cpu.pos_map;
  inp.field_id = GKYL_FIELD_GR_D_B;
  inp.theta_pole_lo = theta_lo;
  inp.theta_pole_up = theta_up;
  inp.chi = 2.0;
  inp.gamma = 1.7;
  inp.use_gpu = false;
  struct gkyl_dg_gr_maxwell_conf_flux_surf *up_cpu =
    gkyl_dg_gr_maxwell_conf_flux_surf_inew(&inp);
  gkyl_dg_gr_maxwell_conf_flux_surf_advance(
    up_cpu, &cpu.local, &cpu.local_ext, cpu.lapse.dev, cpu.shift.dev, cpu.h_ij.dev,
    cpu.h_ij_inv.dev, cpu.det_h.dev, field_cpu, noJ_cpu, cfl_cpu, flux_cpu
  );

  inp.conf_grid = &gpu.grid;
  inp.conf_basis = &gpu.basis;
  inp.pos_map = gpu.pos_map;
  inp.use_gpu = true;
  struct gkyl_dg_gr_maxwell_conf_flux_surf *up_gpu =
    gkyl_dg_gr_maxwell_conf_flux_surf_inew(&inp);
  gkyl_dg_gr_maxwell_conf_flux_surf_advance_cu(
    up_gpu, &gpu.local, &gpu.local_ext, gpu.lapse.dev, gpu.shift.dev, gpu.h_ij.dev,
    gpu.h_ij_inv.dev, gpu.det_h.dev, field_gpu, noJ_gpu, cfl_gpu, flux_gpu
  );

  {
    struct gkyl_array *ho = host_copy(cfl_gpu);
    double err = rel_l2_rng(ho, cfl_cpu, &cpu.local);
    /* cflrate over the whole extended range (upper-edge owners live in the ghost cells). */
    double err_ext = rel_l2_rng(ho, cfl_cpu, &cpu.local_ext);
    CHECK_MSG(err < 1e-12 && err_ext < 1e-12, "conf_flux_surf cflrate (%dx p%d): %.3e/%.3e", cdim,
              poly, err, err_ext);
    gkyl_array_release(ho);
  }
  GR_PARITY("conf_flux_surf", flux_cpu, flux_gpu, &cpu.local);
  GR_PARITY("conf_flux_surf_ext", flux_cpu, flux_gpu, &cpu.local_ext);

  gkyl_dg_gr_maxwell_conf_flux_surf_release(up_cpu);
  gkyl_dg_gr_maxwell_conf_flux_surf_release(up_gpu);
  gkyl_array_release(field_cpu);
  gkyl_array_release(noJ_cpu);
  gkyl_array_release(cfl_cpu);
  gkyl_array_release(flux_cpu);
  gkyl_array_release(field_gpu);
  gkyl_array_release(noJ_gpu);
  gkyl_array_release(cfl_gpu);
  gkyl_array_release(flux_gpu);
  gr_ctx_free(&cpu);
  gr_ctx_free(&gpu);
  return 0;
}

static int
test_gr_divide_Jc(int cdim, int poly, bool rescale)
{
  struct gr_ctx cpu, gpu;
  gr_ctx_init(&cpu, cdim, 1, poly, GKYL_BASIS_MODAL_SERENDIPITY, false);
  gr_ctx_init(&gpu, cdim, 1, poly, GKYL_BASIS_MODAL_SERENDIPITY, true);

  const long vol = cpu.local_ext.volume;
  const long nb = cpu.basis.num_basis;
  struct gkyl_array *in_cpu = mkarr_fill(false, 8 * nb, vol, 1.0, 0.2, 61);
  struct gkyl_array *out_cpu = mkarr(false, 8 * nb, vol);
  struct gkyl_array *in_gpu = mkarr_fill(true, 8 * nb, vol, 1.0, 0.2, 61);
  struct gkyl_array *out_gpu = mkarr(true, 8 * nb, vol);

  if (rescale) {
    gkyl_array_clear(out_cpu, 0.0);
    gkyl_array_clear(out_gpu, 0.0);
    gkyl_dg_gr_maxwell_rescale_Jc(&cpu.basis, &cpu.local, cpu.det_h.dev, in_cpu, out_cpu, false);
    gkyl_dg_gr_maxwell_rescale_Jc_cu(&gpu.basis, &gpu.local, gpu.det_h.dev, in_gpu, out_gpu);
  } else {
    gkyl_array_clear(out_cpu, 0.0);
    gkyl_array_clear(out_gpu, 0.0);
    gkyl_dg_gr_maxwell_divide_Jc(&cpu.basis, &cpu.local, cpu.det_h.dev, in_cpu, out_cpu, false);
    gkyl_dg_gr_maxwell_divide_Jc_cu(&gpu.basis, &gpu.local, gpu.det_h.dev, in_gpu, out_gpu);
  }

  GR_PARITY(rescale ? "rescale_Jc" : "divide_Jc", out_cpu, out_gpu, &cpu.local);

  gkyl_array_release(in_cpu);
  gkyl_array_release(out_cpu);
  gkyl_array_release(in_gpu);
  gkyl_array_release(out_gpu);
  gr_ctx_free(&cpu);
  gr_ctx_free(&gpu);
  return 0;
}

// ---------------------------------------------------------------------------------------------
// SR-vars CPU/GPU parity.
// ---------------------------------------------------------------------------------------------

struct sr_ctx {
  int cdim, vdim, poly;
  struct gkyl_rect_grid conf_grid, vel_grid, phase_grid;
  struct gkyl_basis conf_basis, vel_basis, phase_basis;
  struct gkyl_range conf_local, conf_local_ext, vel_local, vel_local_ext, phase_local,
    phase_local_ext;
  long vol, volv, volp;
  long nb, nvb, npb;
};

static void
sr_ctx_init(struct sr_ctx *c, int cdim, int vdim, int poly)
{
  memset(c, 0, sizeof(*c));
  c->cdim = cdim;
  c->vdim = vdim;
  c->poly = poly;

  double lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];

  for (int d = 0; d < cdim; ++d) {
    lo[d] = 0.1 + 0.02 * d;
    up[d] = lo[d] + 0.3;
    cells[d] = 2;
    ghost[d] = 1;
  }
  gkyl_rect_grid_init(&c->conf_grid, cdim, lo, up, cells);
  gkyl_cart_modal_serendip(&c->conf_basis, cdim, poly);
  gkyl_create_grid_ranges(&c->conf_grid, ghost, &c->conf_local_ext, &c->conf_local);

  for (int d = 0; d < vdim; ++d) {
    lo[d] = -1.0;
    up[d] = 1.0;
    cells[d] = 2;
    ghost[d] = 0;
  }
  gkyl_rect_grid_init(&c->vel_grid, vdim, lo, up, cells);
  gkyl_cart_modal_serendip(&c->vel_basis, vdim, poly);
  gkyl_create_grid_ranges(&c->vel_grid, ghost, &c->vel_local_ext, &c->vel_local);

  for (int d = 0; d < cdim; ++d) {
    lo[d] = 0.1 + 0.02 * d;
    up[d] = lo[d] + 0.3;
    cells[d] = 2;
    ghost[d] = 1;
  }
  for (int d = 0; d < vdim; ++d) {
    lo[cdim + d] = -1.0;
    up[cdim + d] = 1.0;
    cells[cdim + d] = 2;
    ghost[cdim + d] = 0;
  }
  gkyl_rect_grid_init(&c->phase_grid, cdim + vdim, lo, up, cells);
  gkyl_create_grid_ranges(&c->phase_grid, ghost, &c->phase_local_ext, &c->phase_local);
  gkyl_cart_modal_serendip(&c->phase_basis, cdim + vdim, poly);

  c->vol = c->conf_local_ext.volume;
  c->volv = c->vel_local_ext.volume;
  c->volp = c->phase_local_ext.volume;
  c->nb = c->conf_basis.num_basis;
  c->nvb = c->vel_basis.num_basis;
  c->npb = c->phase_basis.num_basis;
}

static int
test_sr_vars(int cdim, int vdim, int poly)
{
  struct sr_ctx c;
  sr_ctx_init(&c, cdim, vdim, poly);

  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM];
  memset(inp_vmap, 0, sizeof(inp_vmap));
  struct gkyl_vlasov_velocity_map *vvm_cpu = gkyl_vlasov_velocity_map_new(
    &c.vel_grid, &c.vel_local, &c.vel_basis, inp_vmap, false, false
  );
  struct gkyl_vlasov_velocity_map *vvm_gpu = gkyl_vlasov_velocity_map_new(
    &c.vel_grid, &c.vel_local, &c.vel_basis, inp_vmap, false, true
  );

  struct gkyl_dg_calc_sr_vars *up_cpu = gkyl_dg_calc_sr_vars_new(
    &c.phase_grid, &c.vel_grid, &c.conf_basis, &c.vel_basis, &c.conf_local, &c.vel_local,
    vvm_cpu, false
  );
  struct gkyl_dg_calc_sr_vars *up_gpu = gkyl_dg_calc_sr_vars_new(
    &c.phase_grid, &c.vel_grid, &c.conf_basis, &c.vel_basis, &c.conf_local, &c.vel_local,
    vvm_gpu, true
  );

  const long nb = c.nb;
  struct gkyl_array *M0_cpu = mkarr_fill(false, nb, c.vol, 1.0, 0.1, 71);
  struct gkyl_array *M1_cpu = mkarr_fill(false, vdim * nb, c.vol, 0.1, 0.05, 72);
  struct gkyl_array *n_cpu = mkarr(false, nb, c.vol);
  struct gkyl_array *M0_gpu = mkarr_fill(true, nb, c.vol, 1.0, 0.1, 71);
  struct gkyl_array *M1_gpu = mkarr_fill(true, vdim * nb, c.vol, 0.1, 0.05, 72);
  struct gkyl_array *n_gpu = mkarr(true, nb, c.vol);

  gkyl_dg_calc_sr_vars_n(up_cpu, M0_cpu, M1_cpu, n_cpu);
  gkyl_dg_calc_sr_vars_n(up_gpu, M0_gpu, M1_gpu, n_gpu);
  GR_PARITY("sr_vars_n", n_cpu, n_gpu, &c.conf_local);

  struct gkyl_array *u_cpu = mkarr_fill(false, vdim * nb, c.vol, 0.1, 0.05, 73);
  struct gkyl_array *u_gpu = mkarr_fill(true, vdim * nb, c.vol, 0.1, 0.05, 73);
  struct gkyl_array *usq_cpu = mkarr(false, vdim * nb, c.vol);
  struct gkyl_array *usq_gpu = mkarr(true, vdim * nb, c.vol);
  struct gkyl_array *gv_cpu = mkarr(false, nb, c.vol);
  struct gkyl_array *gv_gpu = mkarr(true, nb, c.vol);
  struct gkyl_array *gvsq_cpu = mkarr(false, nb, c.vol);
  struct gkyl_array *gvsq_gpu = mkarr(true, nb, c.vol);

  gkyl_dg_calc_sr_vars_GammaV(up_cpu, &c.conf_local, u_cpu, usq_cpu, gv_cpu, gvsq_cpu);
  gkyl_dg_calc_sr_vars_GammaV(up_gpu, &c.conf_local, u_gpu, usq_gpu, gv_gpu, gvsq_gpu);
  GR_PARITY("sr_vars_GammaV_sq", gvsq_cpu, gvsq_gpu, &c.conf_local);
  GR_PARITY("sr_vars_u_i_sq", usq_cpu, usq_gpu, &c.conf_local);

  struct gkyl_array *gam_cpu = mkarr_fill(false, c.nvb, c.volv, 1.0, 0.05, 74);
  struct gkyl_array *gami_cpu = mkarr_fill(false, c.nvb, c.volv, 1.0, 0.05, 75);
  struct gkyl_array *f_cpu = mkarr_fill(false, c.npb, c.volp, 0.2, 0.05, 76);
  struct gkyl_array *p_cpu = mkarr(false, nb, c.vol);
  struct gkyl_array *gam_gpu = mkarr_fill(true, c.nvb, c.volv, 1.0, 0.05, 74);
  struct gkyl_array *gami_gpu = mkarr_fill(true, c.nvb, c.volv, 1.0, 0.05, 75);
  struct gkyl_array *f_gpu = mkarr_fill(true, c.npb, c.volp, 0.2, 0.05, 76);
  struct gkyl_array *p_gpu = mkarr(true, nb, c.vol);

  gkyl_dg_calc_sr_vars_pressure(
    up_cpu, &c.conf_local, &c.phase_local, gam_cpu, gami_cpu, u_cpu, usq_cpu, gv_cpu, gvsq_cpu,
    f_cpu, p_cpu
  );
  gkyl_dg_calc_sr_vars_pressure(
    up_gpu, &c.conf_local, &c.phase_local, gam_gpu, gami_gpu, u_gpu, usq_gpu, gv_gpu, gvsq_gpu,
    f_gpu, p_gpu
  );
  GR_PARITY("sr_vars_pressure", p_cpu, p_gpu, &c.conf_local);

  gkyl_dg_calc_sr_vars_release(up_cpu);
  gkyl_dg_calc_sr_vars_release(up_gpu);
  gkyl_vlasov_velocity_map_release(vvm_cpu);
  gkyl_vlasov_velocity_map_release(vvm_gpu);
  gkyl_array_release(M0_cpu);
  gkyl_array_release(M1_cpu);
  gkyl_array_release(n_cpu);
  gkyl_array_release(M0_gpu);
  gkyl_array_release(M1_gpu);
  gkyl_array_release(n_gpu);
  gkyl_array_release(u_cpu);
  gkyl_array_release(u_gpu);
  gkyl_array_release(usq_cpu);
  gkyl_array_release(usq_gpu);
  gkyl_array_release(gv_cpu);
  gkyl_array_release(gv_gpu);
  gkyl_array_release(gvsq_cpu);
  gkyl_array_release(gvsq_gpu);
  gkyl_array_release(gam_cpu);
  gkyl_array_release(gami_cpu);
  gkyl_array_release(f_cpu);
  gkyl_array_release(p_cpu);
  gkyl_array_release(gam_gpu);
  gkyl_array_release(gami_gpu);
  gkyl_array_release(f_gpu);
  gkyl_array_release(p_gpu);
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Canonical-PB fluid CPU/GPU parity (2x).
// ---------------------------------------------------------------------------------------------

static int
test_pb_fluid(int poly, bool wakatani, bool is_modified)
{
  struct gkyl_rect_grid grid;
  double lo[] = {0.0, 0.0}, up[] = {1.0, 1.0};
  int cells[] = {2, 2};
  gkyl_rect_grid_init(&grid, 2, lo, up, cells);

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, poly);

  struct gkyl_range local, local_ext;
  int ghost[] = {1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_wv_eqn *wv_eqn = wakatani ?
                                 gkyl_wv_can_pb_hasegawa_wakatani_new(1.5, is_modified) :
                                 gkyl_wv_can_pb_hasegawa_mima_new();

  struct gkyl_dg_calc_canonical_pb_fluid_vars *up_cpu = gkyl_dg_calc_canonical_pb_fluid_vars_new(
    &grid, &basis, &local, &local_ext, wv_eqn, false
  );
  struct gkyl_dg_calc_canonical_pb_fluid_vars *up_gpu = gkyl_dg_calc_canonical_pb_fluid_vars_new(
    &grid, &basis, &local, &local_ext, wv_eqn, true
  );

  const long vol = local_ext.volume;
  const long nb = basis.num_basis;
  long nsurf = (long)(poly + 1);

  struct gkyl_array *phi_cpu = mkarr_fill(false, nb, vol, 0.5, 0.1, 81);
  struct gkyl_array *n0_cpu = mkarr_fill(false, nb, vol, 0.8, 0.1, 82);
  struct gkyl_array *fluid_cpu = mkarr_fill(false, 2 * nb, vol, 0.5, 0.1, 83);
  struct gkyl_array *alpha_cpu = mkarr(false, 2 * 8 * nsurf, vol);
  struct gkyl_array *sgn_cpu = mkarr(false, 2 * 8 * nsurf, vol);
  struct gkyl_array *csa_cpu = mkarr(false, 2, vol);
  struct gkyl_array *rhs_cpu = mkarr(false, 2 * nb, vol);

  struct gkyl_array *phi_gpu = mkarr_fill(true, nb, vol, 0.5, 0.1, 81);
  struct gkyl_array *n0_gpu = mkarr_fill(true, nb, vol, 0.8, 0.1, 82);
  struct gkyl_array *fluid_gpu = mkarr_fill(true, 2 * nb, vol, 0.5, 0.1, 83);
  struct gkyl_array *alpha_gpu = mkarr(true, 2 * 8 * nsurf, vol);
  struct gkyl_array *sgn_gpu = mkarr(true, 2 * 8 * nsurf, vol);
  struct gkyl_array *csa_gpu = mkarr(true, 2, vol);
  struct gkyl_array *rhs_gpu = mkarr(true, 2 * nb, vol);

  gkyl_array_clear(alpha_cpu, 0.0);
  gkyl_array_clear(sgn_cpu, 0.0);
  gkyl_array_clear(csa_cpu, 0.0);
  gkyl_array_clear(rhs_cpu, 0.0);
  gkyl_array_clear(alpha_gpu, 0.0);
  gkyl_array_clear(sgn_gpu, 0.0);
  gkyl_array_clear(csa_gpu, 0.0);
  gkyl_array_clear(rhs_gpu, 0.0);

  gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf(
    up_cpu, &local, &local_ext, phi_cpu, alpha_cpu, sgn_cpu, csa_cpu
  );
  gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_cu(
    up_gpu, &local, &local_ext, phi_gpu, alpha_gpu, sgn_gpu, csa_gpu
  );
  GR_PARITY("pb_alpha_surf", alpha_cpu, alpha_gpu, &local);

  gkyl_canonical_pb_fluid_vars_source(up_cpu, &local, phi_cpu, n0_cpu, fluid_cpu, rhs_cpu);
  gkyl_canonical_pb_fluid_vars_source_cu(up_gpu, &local, phi_gpu, n0_gpu, fluid_gpu, rhs_gpu);
  GR_PARITY("pb_source", rhs_cpu, rhs_gpu, &local);

  if (is_modified) {
    // Exercise the fast zonal-subtraction entry on identical inputs (this isolates it from the
    // zonal-average implementation, which has separate CPU/GPU summation orders).
    const long nx = local.upper[0] - local.lower[0] + 1;
    struct gkyl_array *pz_cpu = mkarr_fill(false, nb, nx, 0.3, 0.05, 84);
    struct gkyl_array *nz_cpu = mkarr_fill(false, nb, nx, 0.2, 0.05, 85);
    struct gkyl_array *acz_cpu = mkarr_fill(false, 2 * nb, vol, 0.5, 0.1, 86);
    struct gkyl_array *pz_gpu = mkarr_fill(true, nb, nx, 0.3, 0.05, 84);
    struct gkyl_array *nz_gpu = mkarr_fill(true, nb, nx, 0.2, 0.05, 85);
    struct gkyl_array *acz_gpu = mkarr_fill(true, 2 * nb, vol, 0.5, 0.1, 86);
    struct gkyl_range xr;
    int xlo[] = {local.lower[0]};
    int xup[] = {local.upper[0]};
    gkyl_range_init(&xr, 1, xlo, xup);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &local);
    while (gkyl_range_iter_next(&it)) {
      long loc = gkyl_range_idx(&local, it.idx);
      long loc1 = gkyl_range_idx(&xr, &it.idx[0]);
      up_cpu->subtract_zonal(
        (const double *)gkyl_array_cfetch(pz_cpu, loc1),
        (const double *)gkyl_array_cfetch(nz_cpu, loc1),
        (double *)gkyl_array_fetch(acz_cpu, loc)
      );
    }
    gkyl_dg_calc_canonical_pb_fluid_vars_subtract_zonal_fast_cu(
      up_gpu, &local, &xr, pz_gpu, nz_gpu, acz_gpu
    );
    GR_PARITY("pb_subtract_zonal", acz_cpu, acz_gpu, &local);
    gkyl_array_release(pz_cpu);
    gkyl_array_release(nz_cpu);
    gkyl_array_release(acz_cpu);
    gkyl_array_release(pz_gpu);
    gkyl_array_release(nz_gpu);
    gkyl_array_release(acz_gpu);
  }

  gkyl_dg_calc_canonical_pb_fluid_vars_release(up_cpu);
  gkyl_dg_calc_canonical_pb_fluid_vars_release(up_gpu);
  gkyl_array_release(phi_cpu);
  gkyl_array_release(n0_cpu);
  gkyl_array_release(fluid_cpu);
  gkyl_array_release(alpha_cpu);
  gkyl_array_release(sgn_cpu);
  gkyl_array_release(csa_cpu);
  gkyl_array_release(rhs_cpu);
  gkyl_array_release(phi_gpu);
  gkyl_array_release(n0_gpu);
  gkyl_array_release(fluid_gpu);
  gkyl_array_release(alpha_gpu);
  gkyl_array_release(sgn_gpu);
  gkyl_array_release(csa_gpu);
  gkyl_array_release(rhs_gpu);
  gkyl_wv_eqn_release(wv_eqn);
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Empty-range no-ops on the fast entry points: sentinel outputs must stay untouched.
// ---------------------------------------------------------------------------------------------

static int
check_fast_empty_ranges(void)
{
  struct gkyl_rect_grid grid;
  double lo[] = {0.0, 0.0}, up[] = {1.0, 1.0};
  int cells[] = {2, 2};
  gkyl_rect_grid_init(&grid, 2, lo, up, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);
  struct gkyl_range local, local_ext, empty;
  int ghost[] = {1, 1};
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  make_empty_range(&empty, 2);

  const long vol = local_ext.volume;
  const long nb = basis.num_basis;
  const double sentinel = 123.0;

  // GR-Maxwell divide_Jc.
  {
    struct gkyl_array *in = mkarr_fill(true, 8 * nb, vol, 1.0, 0.1, 91);
    struct gkyl_array *out = mkarr(true, 8 * nb, vol);
    gkyl_array_clear(out, sentinel);
    gkyl_dg_gr_maxwell_divide_Jc_cu(&basis, &empty, NULL, in, out);
    struct gkyl_array *ho = host_copy(out);
    CHECK(all_equal(ho, sentinel));
    gkyl_array_release(ho);
    gkyl_array_release(in);
    gkyl_array_release(out);
  }

  // GR-Maxwell Lorentz force.
  {
    struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM];
    memset(inp_pmap, 0, sizeof(inp_pmap));
    struct gkyl_vlasov_position_map *pm =
      gkyl_vlasov_position_map_new(&grid, &local, &local_ext, &basis, inp_pmap, true);
    struct gkyl_dg_gr_maxwell_lorentz_conf_inp inp;
    memset(&inp, 0, sizeof(inp));
    inp.conf_grid = &grid;
    inp.conf_basis = &basis;
    inp.pos_map = pm;
    inp.vdim = 2;
    inp.qbym = 1.0;
    inp.chi = 1.0;
    inp.gamma = 1.0;
    inp.use_gpu = true;
    struct gkyl_dg_gr_maxwell_lorentz_conf *up = gkyl_dg_gr_maxwell_lorentz_conf_inew(&inp);
    struct gr_node_handle nodes[7];
    struct gr_eval_ctx ec = {.cdim = 2, .vdim = 2};
    nodes[0] = gr_make_nodes(&grid, &basis, 1, 1, gr_eval_lapse, &ec, &local_ext, true);
    nodes[1] = gr_make_nodes(&grid, &basis, 3, 1, gr_eval_shift, &ec, &local_ext, true);
    nodes[2] = gr_make_nodes(&grid, &basis, 6, 1, gr_eval_h_ij, &ec, &local_ext, true);
    nodes[3] = gr_make_nodes(&grid, &basis, 6, 1, gr_eval_h_ij_inv, &ec, &local_ext, true);
    nodes[4] = gr_make_nodes(&grid, &basis, 1, 1, gr_eval_det_h, &ec, &local_ext, true);
    nodes[5] = gr_make_nodes(&grid, &basis, ec.vdim * ec.vdim, 1, gr_eval_vierb, &ec, &local_ext, true);
    nodes[6] = gr_make_nodes(&grid, &basis, ec.vdim * ec.vdim, 1, gr_eval_vierb, &ec, &local_ext, true);
    struct gkyl_array *field = mkarr_fill(true, 8 * nb, vol, 0.4, 0.1, 92);
    struct gkyl_array *qmem = mkarr(true, 6 * nb, vol);
    gkyl_array_clear(qmem, sentinel);
    gkyl_dg_gr_maxwell_lorentz_conf_advance_cu(
      up, &empty, nodes[0].dev, nodes[1].dev, nodes[2].dev, nodes[3].dev, nodes[4].dev,
      nodes[5].dev, nodes[6].dev, field, qmem
    );
    struct gkyl_array *ho = host_copy(qmem);
    CHECK(all_equal(ho, sentinel));
    gkyl_array_release(ho);
    for (int i = 0; i < 7; ++i) {
      gr_free_nodes(nodes[i]);
    }
    gkyl_array_release(field);
    gkyl_array_release(qmem);
    gkyl_dg_gr_maxwell_lorentz_conf_release(up);
    gkyl_vlasov_position_map_release(pm);
  }

  // Canonical-PB alpha_surf and source.
  {
    struct gkyl_wv_eqn *wv_eqn = gkyl_wv_can_pb_hasegawa_wakatani_new(1.5, true);
    struct gkyl_dg_calc_canonical_pb_fluid_vars *up = gkyl_dg_calc_canonical_pb_fluid_vars_new(
      &grid, &basis, &local, &local_ext, wv_eqn, true
    );
    struct gkyl_array *phi = mkarr_fill(true, nb, vol, 0.5, 0.1, 93);
    struct gkyl_array *n0 = mkarr_fill(true, nb, vol, 0.5, 0.1, 94);
    struct gkyl_array *fluid = mkarr_fill(true, 2 * nb, vol, 0.5, 0.1, 95);
    struct gkyl_array *alpha = mkarr(true, 2 * 8 * (long)(basis.poly_order + 1), vol);
    struct gkyl_array *sgn = mkarr(true, 2 * 8 * (long)(basis.poly_order + 1), vol);
    struct gkyl_array *csa = mkarr(true, 2, vol);
    struct gkyl_array *rhs = mkarr(true, 2 * nb, vol);
    gkyl_array_clear(alpha, sentinel);
    gkyl_array_clear(rhs, sentinel);
    // Test each range independently empty and independently NULL on BOTH fast and _cu wrappers.
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_fast_cu(
      up, &empty, &local_ext, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_fast_cu(
      up, NULL, &local_ext, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_fast_cu(
      up, &local, &empty, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_fast_cu(
      up, &local, NULL, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_cu(
      up, &empty, &local_ext, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_cu(
      up, NULL, &local_ext, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_cu(
      up, &local, &empty, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf_cu(
      up, &local, NULL, phi, alpha, sgn, csa
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_subtract_zonal_fast_cu(
      up, &empty, &local, phi, n0, rhs
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_subtract_zonal_fast_cu(
      up, NULL, &local, phi, n0, rhs
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_subtract_zonal_fast_cu(
      up, &local, &empty, phi, n0, rhs
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_subtract_zonal_fast_cu(
      up, &local, NULL, phi, n0, rhs
    );
    gkyl_dg_calc_canonical_pb_fluid_vars_source_fast_cu(up, &empty, phi, n0, NULL, rhs);
    gkyl_canonical_pb_fluid_vars_source_cu(up, NULL, phi, n0, fluid, rhs);
    struct gkyl_array *ho_a = host_copy(alpha);
    struct gkyl_array *ho_r = host_copy(rhs);
    CHECK(all_equal(ho_a, sentinel));
    CHECK(all_equal(ho_r, sentinel));
    gkyl_array_release(ho_a);
    gkyl_array_release(ho_r);
    gkyl_array_release(phi);
    gkyl_array_release(n0);
    gkyl_array_release(fluid);
    gkyl_array_release(alpha);
    gkyl_array_release(sgn);
    gkyl_array_release(csa);
    gkyl_array_release(rhs);
    gkyl_dg_calc_canonical_pb_fluid_vars_release(up);
    gkyl_wv_eqn_release(wv_eqn);
  }

  // GR-Maxwell current deposition and geometric source.
  {
    struct gkyl_dg_gr_maxwell_current_deposition_inp inp;
    memset(&inp, 0, sizeof(inp));
    inp.conf_basis = &basis;
    inp.vdim = 2;
    inp.use_gpu = true;
    struct gkyl_dg_gr_maxwell_current_deposition *cd =
      gkyl_dg_gr_maxwell_current_deposition_inew(&inp);
    struct gr_node_handle nodes[3];
    struct gr_eval_ctx ec = {.cdim = 2, .vdim = 2};
    nodes[0] = gr_make_nodes(&grid, &basis, 1, 1, gr_eval_lapse, &ec, &local_ext, true);
    nodes[1] = gr_make_nodes(&grid, &basis, 3, 1, gr_eval_shift, &ec, &local_ext, true);
    nodes[2] = gr_make_nodes(&grid, &basis, ec.vdim * ec.vdim, 1, gr_eval_vierb, &ec, &local_ext, true);
    struct gkyl_array *m0 = mkarr_fill(true, nb, vol, 1.0, 0.1, 96);
    struct gkyl_array *m1 = mkarr_fill(true, ec.vdim * nb, vol, 0.1, 0.05, 97);
    struct gkyl_array *rhs = mkarr(true, 8 * nb, vol);
    gkyl_array_clear(rhs, sentinel);
    gkyl_dg_gr_maxwell_current_deposition_advance_fast_cu(
      cd, &empty, 1.0, nodes[0].dev, nodes[1].dev, nodes[2].dev, m0, m1, rhs
    );
    struct gkyl_array *ho = host_copy(rhs);
    CHECK(all_equal(ho, sentinel));
    gkyl_array_release(ho);

    struct gkyl_dg_gr_maxwell_geom_source_inp ginp;
    memset(&ginp, 0, sizeof(ginp));
    ginp.conf_grid = &grid;
    ginp.conf_basis = &basis;
    ginp.field_id = GKYL_FIELD_GR_D_B;
    ginp.chi = 1.0;
    ginp.gamma = 1.0;
    ginp.use_gpu = true;
    struct gkyl_dg_gr_maxwell_geom_source *gs = gkyl_dg_gr_maxwell_geom_source_inew(&ginp);
    struct gr_node_handle gf =
      gr_make_nodes(&grid, &basis, 3, 1, gr_eval_geom_factor, &ec, &local_ext, true);
    struct gkyl_array *field = mkarr_fill(true, 8 * nb, vol, 0.4, 0.1, 98);
    gkyl_array_clear(rhs, sentinel);
    gkyl_dg_gr_maxwell_geom_source_advance_fast_cu(gs, &empty, gf.dev, field, rhs);
    ho = host_copy(rhs);
    CHECK(all_equal(ho, sentinel));
    gkyl_array_release(ho);

    // GR-Maxwell conf_flux_surf: test conf_range and conf_range_ext independently empty/NULL.
    {
      int theta_lo[GKYL_MAX_CDIM] = {0}, theta_up[GKYL_MAX_CDIM] = {0};
      struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM];
      memset(inp_pmap, 0, sizeof(inp_pmap));
      struct gkyl_vlasov_position_map *pm = gkyl_vlasov_position_map_new(
        &grid, &local, &local_ext, &basis, inp_pmap, true
      );
      struct gkyl_dg_gr_maxwell_conf_flux_surf_inp finp;
      memset(&finp, 0, sizeof(finp));
      finp.conf_grid = &grid;
      finp.conf_basis = &basis;
      finp.pos_map = pm;
      finp.field_id = GKYL_FIELD_GR_D_B;
      finp.theta_pole_lo = theta_lo;
      finp.theta_pole_up = theta_up;
      finp.chi = 1.0;
      finp.gamma = 1.0;
      finp.use_gpu = true;
      struct gkyl_dg_gr_maxwell_conf_flux_surf *fs =
        gkyl_dg_gr_maxwell_conf_flux_surf_inew(&finp);
      struct gkyl_array *cfl = mkarr(true, 1, vol);
      struct gkyl_array *flux = mkarr(true, 2 * 8 * 2, vol);
      gkyl_array_clear(cfl, sentinel);
      gkyl_array_clear(flux, sentinel);
      gkyl_dg_gr_maxwell_conf_flux_surf_advance_fast_cu(
        fs, &empty, &local_ext, nodes[0].dev, nodes[1].dev, NULL, NULL, NULL, field, field, cfl,
        flux
      );
      gkyl_dg_gr_maxwell_conf_flux_surf_advance_fast_cu(
        fs, NULL, &local_ext, nodes[0].dev, nodes[1].dev, NULL, NULL, NULL, field, field, cfl, flux
      );
      gkyl_dg_gr_maxwell_conf_flux_surf_advance_fast_cu(
        fs, &local, &empty, nodes[0].dev, nodes[1].dev, NULL, NULL, NULL, field, field, cfl, flux
      );
      gkyl_dg_gr_maxwell_conf_flux_surf_advance_fast_cu(
        fs, &local, NULL, nodes[0].dev, nodes[1].dev, NULL, NULL, NULL, field, field, cfl, flux
      );
      gkyl_dg_gr_maxwell_conf_flux_surf_advance_cu(
        fs, &local, &empty, nodes[0].dev, nodes[1].dev, NULL, NULL, NULL, field, field, cfl, flux
      );
      gkyl_dg_gr_maxwell_conf_flux_surf_advance_cu(
        fs, &local, NULL, nodes[0].dev, nodes[1].dev, NULL, NULL, NULL, field, field, cfl, flux
      );
      ho = host_copy(flux);
      CHECK(all_equal(ho, sentinel));
      gkyl_array_release(ho);
      ho = host_copy(cfl);
      CHECK(all_equal(ho, sentinel));
      gkyl_array_release(ho);
      gkyl_array_release(cfl);
      gkyl_array_release(flux);
      gkyl_dg_gr_maxwell_conf_flux_surf_release(fs);
      gkyl_vlasov_position_map_release(pm);
    }

    for (int i = 0; i < 3; ++i) {
      gr_free_nodes(nodes[i]);
    }
    gr_free_nodes(gf);
    gkyl_array_release(m0);
    gkyl_array_release(m1);
    gkyl_array_release(field);
    gkyl_array_release(rhs);
    gkyl_dg_gr_maxwell_current_deposition_release(cd);
    gkyl_dg_gr_maxwell_geom_source_release(gs);
  }

  // SR vars: every fast entry is a no-op for an empty range.
  {
    struct sr_ctx sc;
    sr_ctx_init(&sc, 1, 1, 1);
    struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM];
    memset(inp_vmap, 0, sizeof(inp_vmap));
    struct gkyl_vlasov_velocity_map *vvm = gkyl_vlasov_velocity_map_new(
      &sc.vel_grid, &sc.vel_local, &sc.vel_basis, inp_vmap, false, true
    );
    struct gkyl_dg_calc_sr_vars *up = gkyl_dg_calc_sr_vars_new(
      &sc.phase_grid, &sc.vel_grid, &sc.conf_basis, &sc.vel_basis, &sc.conf_local, &sc.vel_local,
      vvm, true
    );
    struct gkyl_array *M0 = mkarr_fill(true, sc.nb, sc.vol, 1.0, 0.1, 99);
    struct gkyl_array *M1 = mkarr_fill(true, sc.nb * 1, sc.vol, 0.1, 0.05, 100);
    struct gkyl_array *u = mkarr_fill(true, sc.nb, sc.vol, 0.1, 0.05, 101);
    struct gkyl_array *usq = mkarr(true, sc.nb, sc.vol);
    struct gkyl_array *gv = mkarr(true, sc.nb, sc.vol);
    struct gkyl_array *gvsq = mkarr(true, sc.nb, sc.vol);
    struct gkyl_array *n = mkarr(true, sc.nb, sc.vol);
    struct gkyl_array *p = mkarr(true, sc.nb, sc.vol);
    gkyl_array_clear(u, sentinel);
    gkyl_array_clear(usq, sentinel);
    gkyl_array_clear(gv, sentinel);
    gkyl_array_clear(gvsq, sentinel);
    gkyl_array_clear(n, sentinel);
    gkyl_array_clear(p, sentinel);

    gkyl_dg_calc_sr_vars_n_set_fast_cu(up, &empty, M0, M1);
    gkyl_dg_calc_sr_vars_n_copy_fast_cu(up, &empty, M0, n);
    gkyl_dg_calc_sr_vars_GammaV_fast_cu(up, &empty, u, usq, gv, gvsq);
    struct gkyl_range empty_phase;
    make_empty_range(&empty_phase, 2);
    gkyl_dg_calc_sr_vars_pressure_fast_cu(
      up, &empty, &empty_phase, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_fast_cu(
      up, &empty, &sc.phase_local, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_fast_cu(
      up, NULL, &sc.phase_local, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_fast_cu(
      up, &sc.conf_local, &empty_phase, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_fast_cu(
      up, &sc.conf_local, NULL, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_cu(
      up, &empty, &sc.phase_local, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_cu(
      up, NULL, &sc.phase_local, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_cu(
      up, &sc.conf_local, &empty_phase, gv, gv, u, usq, gv, gvsq, u, p
    );
    gkyl_dg_calc_sr_vars_pressure_cu(
      up, &sc.conf_local, NULL, gv, gv, u, usq, gv, gvsq, u, p
    );
    struct gkyl_array *ho = host_copy(n);
    CHECK(all_equal(ho, sentinel));
    gkyl_array_release(ho);
    ho = host_copy(p);
    CHECK(all_equal(ho, sentinel));
    gkyl_array_release(ho);
    ho = host_copy(gv);
    CHECK(all_equal(ho, sentinel));
    gkyl_array_release(ho);

    gkyl_array_release(M0);
    gkyl_array_release(M1);
    gkyl_array_release(u);
    gkyl_array_release(usq);
    gkyl_array_release(gv);
    gkyl_array_release(gvsq);
    gkyl_array_release(n);
    gkyl_array_release(p);
    gkyl_dg_calc_sr_vars_release(up);
    gkyl_vlasov_velocity_map_release(vvm);
  }
  return 0;
}

#endif // GKYL_HAVE_CUDA

int
main(void)
{
  CHECK(check_cpu_divide_Jc_empty() == 0);
  CHECK(check_cpu_pb_alpha_empty() == 0);

#ifdef GKYL_HAVE_CUDA
  CHECK(check_predicates() == 0);
  CHECK(check_fast_empty_ranges() == 0);

  // GR-Maxwell cdim-only modules.
  CHECK(test_gr_geom_source(1, 1) == 0);
  CHECK(test_gr_geom_source(2, 2) == 0);
  CHECK(test_gr_geom_source(3, 1) == 0);
  CHECK(test_gr_conf_flux(1, 1) == 0);
  CHECK(test_gr_conf_flux(2, 2) == 0);
  CHECK(test_gr_conf_flux(3, 1) == 0);
  CHECK(test_gr_divide_Jc(1, 1, false) == 0);
  CHECK(test_gr_divide_Jc(2, 2, true) == 0);
  CHECK(test_gr_divide_Jc(3, 1, false) == 0);

  // GR-Maxwell (cdim, vdim) modules.
  CHECK(test_gr_lorentz(1, 1, 1, GKYL_BASIS_MODAL_SERENDIPITY) == 0);
  CHECK(test_gr_lorentz(1, 3, 2, GKYL_BASIS_MODAL_SERENDIPITY) == 0);
  CHECK(test_gr_lorentz(2, 2, 2, GKYL_BASIS_MODAL_SERENDIPITY) == 0);
  CHECK(test_gr_lorentz(1, 2, 1, GKYL_BASIS_MODAL_SERENDIPITY) == 0);
  CHECK(test_gr_lorentz(2, 3, 1, GKYL_BASIS_MODAL_SERENDIPITY) == 0);
  CHECK(test_gr_lorentz(1, 1, 1, GKYL_BASIS_MODAL_TENSOR) == 0);
  CHECK(test_gr_current_dep(1, 2, 1) == 0);
  CHECK(test_gr_current_dep(1, 3, 2) == 0);
  CHECK(test_gr_current_dep(2, 2, 2) == 0);
  CHECK(test_gr_current_dep(3, 3, 1) == 0);

  // SR vars.
  CHECK(test_sr_vars(1, 1, 1) == 0);
  CHECK(test_sr_vars(1, 1, 2) == 0);
  CHECK(test_sr_vars(1, 3, 2) == 0);
  CHECK(test_sr_vars(2, 1, 1) == 0);
  CHECK(test_sr_vars(1, 2, 1) == 0);
  CHECK(test_sr_vars(2, 2, 2) == 0);
  CHECK(test_sr_vars(2, 3, 1) == 0);
  CHECK(test_sr_vars(2, 3, 2) == 0);
  CHECK(test_sr_vars(3, 3, 1) == 0);

  // Canonical-PB fluid.
  CHECK(test_pb_fluid(1, false, false) == 0);
  CHECK(test_pb_fluid(2, false, false) == 0);
  CHECK(test_pb_fluid(1, true, true) == 0);
  CHECK(test_pb_fluid(2, true, true) == 0);
  CHECK(test_pb_fluid(1, true, false) == 0);

  printf("Wave 6 SR/GR/PB fast paths: GPU predicates, CPU/GPU parity, and empty-range checks passed.\n");
#else
  printf("Wave 6 SR/GR/PB fast paths: CPU checks passed (rebuild with nvcc for GPU checks).\n");
#endif
  return 0;
}
