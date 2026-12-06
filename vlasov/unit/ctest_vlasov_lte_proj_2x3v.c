// Test the fused GPU projection of the non-relativistic LTE distribution in 2x3v p=2
// (vlasov_lte_proj_on_basis_2x3v_cu.cu) against the generic GPU projection and the CPU
// projection, for Gaussian and positivity quadratures. Without CUDA only the CPU
// projection runs (a sanity check of its density).
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_proj_on_basis.h>
#include <gkyl_vlasov_velocity_map.h>

// n, V_drift (3), T/m.
static void
eval_moms(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  fout[0] = 1.0 + 0.2 * cos(x) * sin(y);
  fout[1] = 0.3 + 0.1 * x;
  fout[2] = -0.2 + 0.05 * y;
  fout[3] = 0.1;
  fout[4] = 1.0 + 0.1 * sin(x + y);
}

struct lte_case {
  struct gkyl_rect_grid grid, conf_grid, vel_grid;
  struct gkyl_basis basis, conf_basis, vel_basis;
  struct gkyl_range local, local_ext, conf_local, conf_local_ext, vel_local, vel_local_ext;
  struct gkyl_array *moms_ho;
};

static void
lte_case_init(struct lte_case *c)
{
  int cdim = 2, vdim = 3, poly_order = 2;
  double lower[] = {0.0, 0.0, -4.0, -4.0, -4.0}, upper[] = {2.0, 3.0, 4.0, 4.0, 4.0};
  int cells[] = {2, 3, 4, 4, 4};
  gkyl_rect_grid_init(&c->grid, cdim + vdim, lower, upper, cells);
  gkyl_rect_grid_init(&c->conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&c->vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);
  gkyl_cart_modal_serendip(&c->basis, cdim + vdim, poly_order);
  gkyl_cart_modal_serendip(&c->conf_basis, cdim, poly_order);
  gkyl_cart_modal_serendip(&c->vel_basis, vdim, poly_order);
  gkyl_create_grid_ranges(&c->grid, (int[]){1, 1, 0, 0, 0}, &c->local_ext, &c->local);
  gkyl_create_grid_ranges(&c->conf_grid, (int[]){1, 1}, &c->conf_local_ext, &c->conf_local);
  gkyl_create_grid_ranges(&c->vel_grid, (int[]){0, 0, 0}, &c->vel_local_ext, &c->vel_local);

  c->moms_ho =
    gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * c->conf_basis.num_basis, c->conf_local_ext.volume);
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(&c->conf_grid, &c->conf_basis, poly_order + 1, vdim + 2, eval_moms, 0);
  gkyl_proj_on_basis_advance(proj, 0.0, &c->conf_local, c->moms_ho);
  gkyl_proj_on_basis_release(proj);
}

// Project the LTE distribution of the case's moments, on the host or the device (with or
// without the fused kernel), returning a host copy.
static struct gkyl_array *
lte_project(struct lte_case *c, enum gkyl_quad_type quad_type, bool use_gpu, bool fused)
{
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map = gkyl_vlasov_velocity_map_new(
    &c->vel_grid, &c->vel_local, &c->vel_basis, inp_vmap, false, use_gpu
  );
  struct gkyl_array *hamil_ho =
    gkyl_array_new(GKYL_DOUBLE, c->vel_basis.num_basis, c->vel_local.volume);
  struct gkyl_array *gamma_inv_ho =
    gkyl_array_new(GKYL_DOUBLE, c->vel_basis.num_basis, c->vel_local.volume);
  struct gkyl_vlasov_velocity_map *vel_map_ho = gkyl_vlasov_velocity_map_new(
    &c->vel_grid, &c->vel_local, &c->vel_basis, inp_vmap, false, false
  );
  gkyl_dg_vlasov_calc_hamil(
    &c->vel_grid, &c->vel_basis, &c->vel_local, GKYL_MODEL_DEFAULT, vel_map_ho, hamil_ho,
    gamma_inv_ho, false
  );
  gkyl_vlasov_velocity_map_release(vel_map_ho);

  struct gkyl_array *hamil = hamil_ho, *moms = c->moms_ho;
  struct gkyl_array *f = 0;
  if (use_gpu) {
    hamil = gkyl_array_cu_dev_new(GKYL_DOUBLE, hamil_ho->ncomp, hamil_ho->size);
    gkyl_array_copy(hamil, hamil_ho);
    moms = gkyl_array_cu_dev_new(GKYL_DOUBLE, c->moms_ho->ncomp, c->moms_ho->size);
    gkyl_array_copy(moms, c->moms_ho);
    f = gkyl_array_cu_dev_new(GKYL_DOUBLE, c->basis.num_basis, c->local_ext.volume);
  } else {
    hamil = gkyl_array_acquire(hamil_ho);
    moms = gkyl_array_acquire(c->moms_ho);
    f = gkyl_array_new(GKYL_DOUBLE, c->basis.num_basis, c->local_ext.volume);
  }

  struct gkyl_vlasov_lte_proj_on_basis_inp inp = {
    .phase_grid = &c->grid,
    .vel_grid = &c->vel_grid,
    .conf_basis = &c->conf_basis,
    .vel_basis = &c->vel_basis,
    .phase_basis = &c->basis,
    .conf_range = &c->conf_local,
    .conf_range_ext = &c->conf_local_ext,
    .vel_range = &c->vel_local,
    .phase_range = &c->local,
    .vel_map = vel_map,
    .hamil = hamil,
    .hamil_range = &c->vel_local,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .quad_type = quad_type,
    .use_gpu = use_gpu,
    .disable_fused_kernel = !fused,
  };
  gkyl_vlasov_lte_proj_on_basis *proj = gkyl_vlasov_lte_proj_on_basis_inew(&inp);
  gkyl_vlasov_lte_proj_on_basis_advance(proj, &c->local, &c->conf_local, moms, f);
  gkyl_vlasov_lte_proj_on_basis_release(proj);

  struct gkyl_array *f_ho = gkyl_array_new(GKYL_DOUBLE, f->ncomp, f->size);
  gkyl_array_copy(f_ho, f);
  gkyl_array_release(f);
  gkyl_array_release(moms);
  gkyl_array_release(hamil);
  gkyl_array_release(hamil_ho);
  gkyl_array_release(gamma_inv_ho);
  gkyl_vlasov_velocity_map_release(vel_map);
  return f_ho;
}

// Maximum difference of a and b on range, relative to the maximum of |b|.
static double
rel_diff(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *range)
{
  double dmax = 0.0, bmax = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *da = gkyl_array_cfetch(a, loc), *db = gkyl_array_cfetch(b, loc);
    for (int k = 0; k < a->ncomp; ++k) {
      dmax = fmax(dmax, fabs(da[k] - db[k]));
      bmax = fmax(bmax, fabs(db[k]));
    }
  }
  return bmax > 0.0 ? dmax / bmax : dmax;
}

static void
check_quad(enum gkyl_quad_type quad_type)
{
  struct lte_case c;
  lte_case_init(&c);
  struct gkyl_array *f_cpu = lte_project(&c, quad_type, false, false);
  // The CPU projection is not trivial (its density rescale is exact to round-off).
  const double *f0 = gkyl_array_cfetch(f_cpu, gkyl_range_idx(&c.local, (int[]){1, 1, 2, 2, 2}));
  TEST_CHECK(f0[0] > 0.0);

#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *f_fused = lte_project(&c, quad_type, true, true);
  struct gkyl_array *f_generic = lte_project(&c, quad_type, true, false);
  double d_gen = rel_diff(f_fused, f_generic, &c.local);
  double d_cpu = rel_diff(f_fused, f_cpu, &c.local);
  TEST_CHECK(d_gen < 1e-12);
  TEST_MSG("fused vs generic GPU: %.3e", d_gen);
  TEST_CHECK(d_cpu < 1e-12);
  TEST_MSG("fused GPU vs CPU: %.3e", d_cpu);
  // Outside the projected range the fused path leaves zeros.
  bool zero_ghosts = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &c.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_range_contains_idx(&c.local, iter.idx)) {
      const double *fg = gkyl_array_cfetch(f_fused, gkyl_range_idx(&c.local_ext, iter.idx));
      for (int k = 0; k < f_fused->ncomp; ++k) {
        zero_ghosts = zero_ghosts && fg[k] == 0.0;
      }
    }
  }
  TEST_CHECK(zero_ghosts);
  gkyl_array_release(f_fused);
  gkyl_array_release(f_generic);
#endif

  gkyl_array_release(f_cpu);
  gkyl_array_release(c.moms_ho);
}

static void
test_lte_2x3v_gauss(void)
{
  check_quad(GKYL_GAUSS_QUAD);
}

static void
test_lte_2x3v_positivity(void)
{
  check_quad(GKYL_POSITIVITY_QUAD);
}

TEST_LIST = {
  {"lte_2x3v_gauss", test_lte_2x3v_gauss},
  {"lte_2x3v_positivity", test_lte_2x3v_positivity},
  {NULL, NULL}
};
