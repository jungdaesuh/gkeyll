#include <gkyl_fem_poisson_kernels.h>

long
fem_poisson_num_nodes_global_1x_ser_p1_periodicx(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  return nx;
}

long
fem_poisson_num_nodes_global_1x_ser_p2_periodicx(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  return 2L * (nx - 1L) + 2L;
}

long
fem_poisson_num_nodes_global_1x_ser_p1_nonperiodicx(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  return nx + 1L;
}

long
fem_poisson_num_nodes_global_1x_ser_p2_nonperiodicx(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  return 2L * (nx - 1L) + 3L;
}

long
fem_poisson_num_nodes_global_2x_ser_p1_periodicx_periodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return ny + (nx - 1L) * (ny - 1L) + nx - 1L;
}

long
fem_poisson_num_nodes_global_2x_ser_p2_periodicx_periodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return 3L * (nx - 1L) * (ny - 1L) + 3L * (ny - 1L) + 3L * (nx - 1L) + 3L;
}

long
fem_poisson_num_nodes_global_2x_ser_p1_periodicx_nonperiodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return ny + (nx - 1L) * (ny - 1L) + 2L * (nx - 1L) + 1L;
}

long
fem_poisson_num_nodes_global_2x_ser_p2_periodicx_nonperiodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return 3L * (nx - 1L) * (ny - 1L) + 3L * (ny - 1L) + 5L * (nx - 1L) + 5L;
}

long
fem_poisson_num_nodes_global_2x_ser_p1_nonperiodicx_periodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return (nx - 1L) * (ny - 1L) + 2L * (ny - 1L) + nx + 1L;
}

long
fem_poisson_num_nodes_global_2x_ser_p2_nonperiodicx_periodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return 3L * (nx - 1L) * (ny - 1L) + 5L * (ny - 1L) + 3L * (nx - 1L) + 5L;
}

long
fem_poisson_num_nodes_global_2x_ser_p1_nonperiodicx_nonperiodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return (nx - 1L) * (ny - 1L) + 2L * (ny - 1L) + 2L * (nx - 1L) + 4L;
}

long
fem_poisson_num_nodes_global_2x_ser_p2_nonperiodicx_nonperiodicy(const int *numCells)
{
  // numCells:       number of cells in each direction.
  long nx = (long)numCells[0];
  long ny = (long)numCells[1];
  return 3L * (nx - 1L) * (ny - 1L) + 5L * (ny - 1L) + 5L * (nx - 1L) + 8L;
}
