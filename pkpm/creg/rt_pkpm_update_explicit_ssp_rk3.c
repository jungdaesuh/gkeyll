// The SSP-RK3 stepper of the PKPM app (pkpm_update_explicit_ssp_rk3) on host and device arrays:
// a step that rejects stage 2 or stage 3 and retries with the smaller time step ends in the state of
// a step taken with that time step from the start, bit for bit, and of the former stepper's
// arithmetic (stage 3 combined into the stage array, then copied into the state); an accepted step
// copies no array range; a stage-3 rejection counts as one stage-3 failure and no stage-2 failure;
// and the field limiter of every stage, stage 1 included, limits the field the stage's forward Euler
// update wrote (em1 in stage 1, emnew in stages 2 and 3).
//
// The test isolates the stepper: this executable defines pkpm_forward_euler, the two limiters and
// gkyl_array_copy_range, which take the place of the library's definitions for every call the
// library makes through its procedure linkage table (ELF symbol interposition; the stepper calls
// them there, see objdump -d). The forward Euler update is out = in + dt_actual*rate with a fixed
// rate per array, and its CFL-limited time step follows a script, which rejects the stage the test
// chooses; the species limiter does nothing; the field limiter records the array it receives and
// halves it (exact in binary64), so a stage whose limiter misses the stage's field changes the final
// field; gkyl_array_copy_range counts its calls and copies.
//
// A regression test of the app layer (creg/), run as rt_pkpm_update_explicit_ssp_rk3 [-g]: without
// -g it runs on the host; with -g (GPU builds) on the device and the host. Every failed check is
// reported, and the program exits with EXIT_FAILURE if any failed.
#include <gkyl_alloc.h>
#include <gkyl_app_priv.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_pkpm_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

#include <rt_arg_parse.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

enum { RK3_NUM_SPECIES = 2, RK3_MAX_CALLS = 16 };

// Factor the stand-in field limiter scales the field by.
#define RK3_EM_LIMITER_SCALE 0.5

// Fixed rates of the stand-in forward Euler update, one per state array.
static struct {
  const struct gkyl_array *rate_f[RK3_NUM_SPECIES], *rate_fluid[RK3_NUM_SPECIES], *rate_em;
  // dt_actual of call k is dt * dt_factor[k] (1 accepts the stage's time step, < 1 rejects it).
  double dt_factor[RK3_MAX_CALLS];
  int num_calls; // forward Euler calls so far
  int num_copy_range; // gkyl_array_copy_range calls so far
  // Field written by forward Euler call k, field limited by field limiter call k.
  const struct gkyl_array *euler_em[RK3_MAX_CALLS], *limited_em[RK3_MAX_CALLS];
  int num_em_limits; // pkpm_field_limiter calls so far
} rk3_ctx;

// Number of checks of the run, and of failed ones.
static int rk3_num_checks = 0, rk3_num_failed = 0;

// Counts a check and reports it when it fails: cond false prints FAILED with the printf-style message.
static void
rk3_check(bool cond, const char *fmt, ...)
{
  rk3_num_checks += 1;
  if (!cond) {
    rk3_num_failed += 1;
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "FAILED: ");
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
  }
}

// A check the run cannot continue past: reports it and exits with EXIT_FAILURE.
static void
rk3_require(bool cond, const char *what)
{
  if (!cond) {
    fprintf(stderr, "FAILED (fatal): %s\n", what);
    exit(EXIT_FAILURE);
  }
}

static void
rk3_euler(
  struct gkyl_array *out, const struct gkyl_array *inp, double dt, const struct gkyl_array *rate
)
{
  gkyl_array_accumulate(gkyl_array_set(out, 1.0, inp), dt, rate);
}

void
pkpm_forward_euler(
  gkyl_pkpm_app *app, double tcurr, double dt, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *fout[],
  struct gkyl_array *fluidout[], struct gkyl_array *emout, struct gkyl_update_status *st
)
{
  rk3_require(rk3_ctx.num_calls < RK3_MAX_CALLS, "too many forward Euler calls");
  rk3_ctx.euler_em[rk3_ctx.num_calls] = emout;
  double dta = dt * rk3_ctx.dt_factor[rk3_ctx.num_calls++];
  st->dt_actual = dta;
  st->dt_suggested = dta;
  for (int i = 0; i < app->num_species; ++i) {
    rk3_euler(fout[i], fin[i], dta, rk3_ctx.rate_f[i]);
    rk3_euler(fluidout[i], fluidin[i], dta, rk3_ctx.rate_fluid[i]);
  }
  rk3_euler(emout, emin, dta, rk3_ctx.rate_em);
}

void
pkpm_fluid_species_limiter(
  gkyl_pkpm_app *app, struct pkpm_species *species, struct gkyl_array *fin, struct gkyl_array *fluid
)
{
}

void
pkpm_field_limiter(gkyl_pkpm_app *app, struct pkpm_field *field, struct gkyl_array *em)
{
  rk3_require(rk3_ctx.num_em_limits < RK3_MAX_CALLS, "too many field limiter calls");
  rk3_ctx.limited_em[rk3_ctx.num_em_limits++] = em;
  gkyl_array_scale(em, RK3_EM_LIMITER_SCALE);
}

struct gkyl_array *
gkyl_array_copy_range(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  rk3_ctx.num_copy_range += 1;
  return gkyl_array_set_range(out, 1.0, inp, range);
}

// Doubles with random sign and mantissa and an exponent spread over 2^-20..2^20; a xorshift64
// sequence keeps the arrays reproducible.
static struct gkyl_array *
rk3_array(bool on_gpu, int ncomp, long size, uint64_t seed)
{
  struct gkyl_array *host = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  double *data = host->data;
  uint64_t x = seed;
  for (size_t i = 0; i < host->size * host->ncomp; ++i) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    double mantissa = 1.0 + (double)(x >> 12) / 4503599627370496.0;
    int exponent = (int)((x >> 3) % 41) - 20;
    data[i] = ((x & 1) ? -1.0 : 1.0) * ldexp(mantissa, exponent);
  }
  if (!on_gpu) {
    return host;
  }
  struct gkyl_array *dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size);
  gkyl_array_copy(dev, host);
  gkyl_array_release(host);
  return dev;
}

static struct gkyl_array *
rk3_clone(const struct gkyl_array *arr)
{
  struct gkyl_array *out = gkyl_array_is_cu_dev(arr) ?
                             gkyl_array_cu_dev_new(arr->type, arr->ncomp, arr->size) :
                             gkyl_array_new(arr->type, arr->ncomp, arr->size);
  return gkyl_array_copy(out, arr);
}

// True when two arrays of the same shape hold the same bytes.
static bool
rk3_equal(const struct gkyl_array *lhs, const struct gkyl_array *rhs)
{
  struct gkyl_array *lhs_ho = gkyl_array_new(GKYL_DOUBLE, lhs->ncomp, lhs->size);
  struct gkyl_array *rhs_ho = gkyl_array_new(GKYL_DOUBLE, rhs->ncomp, rhs->size);
  gkyl_array_copy(lhs_ho, lhs);
  gkyl_array_copy(rhs_ho, rhs);
  bool equal = memcmp(lhs_ho->data, rhs_ho->data, lhs->size * lhs->esznc) == 0;
  gkyl_array_release(rhs_ho);
  gkyl_array_release(lhs_ho);
  return equal;
}

// A stand-in app with the arrays and ranges the stepper uses: the states (f, fluid, em), their
// stage arrays, and the extended ranges the arrays are allocated on.
struct rk3_app {
  gkyl_pkpm_app *app;
  struct pkpm_species species[RK3_NUM_SPECIES];
  struct pkpm_field field;
};

static void
rk3_app_init(
  struct rk3_app *rapp, bool on_gpu, const struct gkyl_range *conf_ext,
  const struct gkyl_range *phase_ext
)
{
  rapp->app = gkyl_calloc(1, sizeof(*rapp->app));
  memset(rapp->species, 0, sizeof(rapp->species));
  memset(&rapp->field, 0, sizeof(rapp->field));
  gkyl_pkpm_app *app = rapp->app;
  app->use_gpu = on_gpu;
  app->num_species = RK3_NUM_SPECIES;
  app->species = rapp->species;
  app->field = &rapp->field;
  app->local_ext = *conf_ext;
  for (int i = 0; i < RK3_NUM_SPECIES; ++i) {
    struct pkpm_species *s = &rapp->species[i];
    s->local_ext = *phase_ext;
    s->f = rk3_array(on_gpu, 4 + 2 * i, phase_ext->volume, 0x9e3779b97f4a7c15ull + i);
    s->f1 = rk3_array(on_gpu, 4 + 2 * i, phase_ext->volume, 0x1111ull + i);
    s->fnew = rk3_array(on_gpu, 4 + 2 * i, phase_ext->volume, 0x2222ull + i);
    s->fluid = rk3_array(on_gpu, 3, conf_ext->volume, 0xbf58476d1ce4e5b9ull + i);
    s->fluid1 = rk3_array(on_gpu, 3, conf_ext->volume, 0x3333ull + i);
    s->fluidnew = rk3_array(on_gpu, 3, conf_ext->volume, 0x4444ull + i);
  }
  rapp->field.em = rk3_array(on_gpu, 8, conf_ext->volume, 0x94d049bb133111ebull);
  rapp->field.em1 = rk3_array(on_gpu, 8, conf_ext->volume, 0x5555ull);
  rapp->field.emnew = rk3_array(on_gpu, 8, conf_ext->volume, 0x6666ull);
}

static void
rk3_app_release(struct rk3_app *rapp)
{
  for (int i = 0; i < RK3_NUM_SPECIES; ++i) {
    struct pkpm_species *s = &rapp->species[i];
    gkyl_array_release(s->f);
    gkyl_array_release(s->f1);
    gkyl_array_release(s->fnew);
    gkyl_array_release(s->fluid);
    gkyl_array_release(s->fluid1);
    gkyl_array_release(s->fluidnew);
  }
  gkyl_array_release(rapp->field.em);
  gkyl_array_release(rapp->field.em1);
  gkyl_array_release(rapp->field.emnew);
  gkyl_free(rapp->app);
}

// The step of the former stepper on (f, fluid, em) with time step dt and the stand-in forward Euler
// update, followed in every stage by the stand-in field limiter when limit is true (em): each stage
// combined into a stage array, stage 3 then copied into the state.
static void
rk3_reference_euler(
  struct gkyl_array *out, const struct gkyl_array *inp, double dt, const struct gkyl_array *rate,
  bool limit
)
{
  rk3_euler(out, inp, dt, rate);
  if (limit) {
    gkyl_array_scale(out, RK3_EM_LIMITER_SCALE);
  }
}

static void
rk3_reference_step(
  struct gkyl_array *state, double dt, const struct gkyl_array *rate, bool limit,
  const struct gkyl_range *rng
)
{
  struct gkyl_array *stage1 = rk3_clone(state), *stage_new = rk3_clone(state);
  rk3_reference_euler(stage1, state, dt, rate, limit);
  rk3_reference_euler(stage_new, stage1, dt, rate, limit);
  array_combine(stage1, 3.0 / 4.0, state, 1.0 / 4.0, stage_new, rng);
  rk3_reference_euler(stage_new, stage1, dt, rate, limit);
  struct gkyl_array *combined = rk3_clone(state);
  array_combine(combined, 1.0 / 3.0, state, 2.0 / 3.0, stage_new, rng);
  gkyl_array_copy(state, combined);
  gkyl_array_release(combined);
  gkyl_array_release(stage_new);
  gkyl_array_release(stage1);
}

// Run the stepper from the same initial state twice: once with dt0 and the forward Euler call
// reject_call (0-based; -1 for none) returning half the stage's time step, once with the time step
// the first run ends with and no rejection. The two runs and the former stepper's arithmetic end in
// the same states, the stepper counts the rejection against the rejected stage only, every field
// limiter call limits the field its stage's forward Euler update wrote (em1 in stage 1), and neither
// accepted step copies a range.
static void
test_rk3_retry(bool on_gpu, int reject_call)
{
  double lower[] = {-1.0, 0.0, -3.0}, upper[] = {1.0, 2.0, 3.0};
  int cells[] = {6, 5, 4}, ghost[] = {1, 1, 0};
  struct gkyl_rect_grid conf_grid, phase_grid;
  gkyl_rect_grid_init(&conf_grid, 2, lower, upper, cells);
  gkyl_rect_grid_init(&phase_grid, 3, lower, upper, cells);
  struct gkyl_range conf, conf_ext, phase, phase_ext;
  gkyl_create_grid_ranges(&conf_grid, ghost, &conf_ext, &conf);
  gkyl_create_grid_ranges(&phase_grid, ghost, &phase_ext, &phase);

  struct rk3_app retried, direct;
  rk3_app_init(&retried, on_gpu, &conf_ext, &phase_ext);
  rk3_app_init(&direct, on_gpu, &conf_ext, &phase_ext);
  struct gkyl_array *rate_f[RK3_NUM_SPECIES], *rate_fluid[RK3_NUM_SPECIES];
  for (int i = 0; i < RK3_NUM_SPECIES; ++i) {
    rate_f[i] = rk3_array(on_gpu, 4 + 2 * i, phase_ext.volume, 0x7777ull + i);
    rate_fluid[i] = rk3_array(on_gpu, 3, conf_ext.volume, 0x8888ull + i);
    rk3_ctx.rate_f[i] = rate_f[i];
    rk3_ctx.rate_fluid[i] = rate_fluid[i];
  }
  struct gkyl_array *rate_em = rk3_array(on_gpu, 8, conf_ext.volume, 0x9999ull);
  rk3_ctx.rate_em = rate_em;

  // The former stepper's states from the initial ones, with the final time step.
  const double dt0 = 0.375, dt = reject_call >= 0 ? 0.5 * dt0 : dt0;
  struct gkyl_array *ref_f[RK3_NUM_SPECIES], *ref_fluid[RK3_NUM_SPECIES];
  for (int i = 0; i < RK3_NUM_SPECIES; ++i) {
    ref_f[i] = rk3_clone(retried.species[i].f);
    ref_fluid[i] = rk3_clone(retried.species[i].fluid);
    rk3_reference_step(ref_f[i], dt, rate_f[i], false, &phase_ext);
    rk3_reference_step(ref_fluid[i], dt, rate_fluid[i], false, &conf_ext);
  }
  struct gkyl_array *ref_em = rk3_clone(retried.field.em);
  rk3_reference_step(ref_em, dt, rate_em, true, &conf_ext);

  for (int k = 0; k < RK3_MAX_CALLS; ++k) {
    rk3_ctx.dt_factor[k] = k == reject_call ? 0.5 : 1.0;
  }
  const char *where = on_gpu ? "device" : "host";
  rk3_ctx.num_calls = 0;
  rk3_ctx.num_copy_range = 0;
  rk3_ctx.num_em_limits = 0;
  struct gkyl_update_status st = pkpm_update_explicit_ssp_rk3(retried.app, dt0);
  if (on_gpu) {
    checkCuda(cudaGetLastError());
  }
  rk3_check(
    st.success && st.dt_actual == dt, "%s, rejected call %d: step status %d, dt_actual %g", where,
    reject_call, st.success, st.dt_actual
  );
  rk3_check(
    rk3_ctx.num_calls == (reject_call >= 0 ? reject_call + 1 + 3 : 3),
    "%s, rejected call %d: %d forward Euler calls", where, reject_call, rk3_ctx.num_calls
  );
  rk3_check(
    retried.app->stat.nstage_2_fail == (reject_call == 1 ? 1 : 0),
    "%s, rejected call %d: %ld stage-2 failures", where, reject_call,
    retried.app->stat.nstage_2_fail
  );
  rk3_check(
    retried.app->stat.nstage_3_fail == (reject_call == 2 ? 1 : 0),
    "%s, rejected call %d: %ld stage-3 failures", where, reject_call,
    retried.app->stat.nstage_3_fail
  );
  rk3_check(
    rk3_ctx.num_copy_range == 0, "%s, rejected call %d: the stepper copied %d ranges", where,
    reject_call, rk3_ctx.num_copy_range
  );
  // Each stage limits the field its forward Euler update wrote: em1 in stage 1 (calls 0 and, after
  // a rejection, reject_call + 1), emnew in stages 2 and 3.
  rk3_check(
    rk3_ctx.num_em_limits == rk3_ctx.num_calls, "%s, rejected call %d: %d field limiter calls",
    where, reject_call, rk3_ctx.num_em_limits
  );
  for (int k = 0; k < rk3_ctx.num_em_limits && k < rk3_ctx.num_calls; ++k) {
    bool stage_1 = k == 0 || k == reject_call + 1;
    const struct gkyl_array *stage_em = stage_1 ? retried.field.em1 : retried.field.emnew;
    rk3_check(
      rk3_ctx.euler_em[k] == stage_em && rk3_ctx.limited_em[k] == stage_em,
      "%s, rejected call %d: stage %s call %d limits %s, not the %s its update wrote", where,
      reject_call, stage_1 ? "1" : "2/3", k,
      rk3_ctx.limited_em[k] == retried.field.em1 ?
        "em1" :
        (rk3_ctx.limited_em[k] == retried.field.emnew ? "emnew" : "another array"),
      stage_1 ? "em1" : "emnew"
    );
  }

  for (int k = 0; k < RK3_MAX_CALLS; ++k) {
    rk3_ctx.dt_factor[k] = 1.0;
  }
  rk3_ctx.num_calls = 0;
  rk3_ctx.num_copy_range = 0;
  rk3_ctx.num_em_limits = 0;
  st = pkpm_update_explicit_ssp_rk3(direct.app, dt);
  if (on_gpu) {
    checkCuda(cudaGetLastError());
  }
  rk3_check(
    st.success && st.dt_actual == dt && rk3_ctx.num_calls == 3 && rk3_ctx.num_copy_range == 0,
    "%s, direct step: status %d, dt_actual %g, %d forward Euler calls, %d copied ranges", where,
    st.success, st.dt_actual, rk3_ctx.num_calls, rk3_ctx.num_copy_range
  );

  for (int i = 0; i < RK3_NUM_SPECIES; ++i) {
    rk3_check(
      rk3_equal(retried.species[i].f, direct.species[i].f) &&
        rk3_equal(retried.species[i].fluid, direct.species[i].fluid),
      "%s, rejected call %d: species %d differs from the direct step's", where, reject_call, i
    );
    rk3_check(
      rk3_equal(retried.species[i].f, ref_f[i]),
      "%s, rejected call %d: species %d f differs from the former stepper's", where, reject_call, i
    );
    rk3_check(
      rk3_equal(retried.species[i].fluid, ref_fluid[i]),
      "%s, rejected call %d: species %d fluid differs from the former stepper's", where,
      reject_call, i
    );
  }
  rk3_check(
    rk3_equal(retried.field.em, direct.field.em),
    "%s, rejected call %d: em differs from the direct step's", where, reject_call
  );
  rk3_check(
    rk3_equal(retried.field.em, ref_em),
    "%s, rejected call %d: em differs from the former stepper's with every stage limited", where,
    reject_call
  );

  gkyl_array_release(ref_em);
  for (int i = 0; i < RK3_NUM_SPECIES; ++i) {
    gkyl_array_release(ref_fluid[i]);
    gkyl_array_release(ref_f[i]);
    gkyl_array_release(rate_fluid[i]);
    gkyl_array_release(rate_f[i]);
  }
  gkyl_array_release(rate_em);
  rk3_app_release(&direct);
  rk3_app_release(&retried);
}

static void
test_rk3_retry_all(bool on_gpu)
{
  test_rk3_retry(on_gpu, -1); // accepted at once
  test_rk3_retry(on_gpu, 1); // stage 2 rejected
  test_rk3_retry(on_gpu, 2); // stage 3 rejected
}

int
main(int argc, char **argv)
{
  struct gkyl_app_args app_args = parse_app_args(argc, argv);
  bool use_gpu = false;
#ifdef GKYL_HAVE_CUDA
  use_gpu = app_args.use_gpu;
#endif
  if (use_gpu) {
    test_rk3_retry_all(true);
  }
  test_rk3_retry_all(false);

  printf(
    "rt_pkpm_update_explicit_ssp_rk3 (%s): %d checks, %d failed\n",
    use_gpu ? "device and host" : "host", rk3_num_checks, rk3_num_failed
  );
  return rk3_num_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
