// Private header: not for direct use
#pragma once

// Child-process harness of the unit tests of a library's error exit (a checkCuda that terminates
// the process). The parent runs one acutest test of its own executable again in a child: fork, then
// exec of /proc/self/exe, so that the child starts without the parent's CUDA state. The child finds
// GKYL_UNIT_EXIT_CHILD_ENV ("<mode>:<page fd>") in its environment, runs the library call with the
// mode the parent chose and records what it reached in a page that it shares with the parent: a
// POSIX shared-memory object (shmem, which cudaHostRegister accepts, unlike a disk file's pages)
// that the child also registers with CUDA (mapped, portable), so that kernels write into it and the
// parent reads it after the child is gone, whatever way the child ended.
//
// Parent: page = gkyl_unit_exit_page_new(); fill page.data; run = gkyl_unit_exit_child_run(test,
// mode, page); check run.status, run.output and page.data; gkyl_unit_exit_page_release(page).
// Child: gkyl_unit_exit_child_of(&child) is true in the child only; the test body then uses
// child.mode, child.page (host address) and child.page_dev (device address), and calls
// gkyl_unit_exit_child_release(&child) if the library call returned.

#include <gkyl_util.h>

#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define GKYL_UNIT_EXIT_CHILD_ENV "GKYL_UNIT_EXIT_CHILD"
#define GKYL_UNIT_EXIT_PAGE_BYTES 4096
#define GKYL_UNIT_EXIT_OUTPUT_BYTES 16384

// Page shared between the parent and its child: an unlinked POSIX shared-memory object mapped
// MAP_SHARED.
struct gkyl_unit_exit_page {
  int fd;
  void *data; // GKYL_UNIT_EXIT_PAGE_BYTES, zero-filled when created
};

// Exit status and combined stdout and stderr of one child.
struct gkyl_unit_exit_run {
  int status; // as returned by waitpid
  char output[GKYL_UNIT_EXIT_OUTPUT_BYTES]; // NUL-terminated, truncated to fit
};

// What gkyl_unit_exit_child_of gives the child.
struct gkyl_unit_exit_child {
  int mode; // the parent's mode
  void *page; // the shared page, registered with CUDA
  void *page_dev; // its device address
};

static struct gkyl_unit_exit_page
gkyl_unit_exit_page_new(void)
{
  static int serial = 0;
  char name[64];
  snprintf(name, sizeof(name), "/gkyl_unit_exit_%d_%d", (int)getpid(), serial++);
  struct gkyl_unit_exit_page page;
  page.fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
  if (page.fd < 0 || shm_unlink(name) != 0 || ftruncate(page.fd, GKYL_UNIT_EXIT_PAGE_BYTES) != 0) {
    perror("gkyl_unit_exit_page_new");
    exit(EXIT_FAILURE);
  }
  page.data = mmap(0, GKYL_UNIT_EXIT_PAGE_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, page.fd, 0);
  if (page.data == MAP_FAILED) {
    perror("gkyl_unit_exit_page_new");
    exit(EXIT_FAILURE);
  }
  return page;
}

static void
gkyl_unit_exit_page_release(struct gkyl_unit_exit_page page)
{
  munmap(page.data, GKYL_UNIT_EXIT_PAGE_BYTES);
  close(page.fd);
}

// Runs test `test` of this executable (acutest, --no-exec) in a child process with mode `mode` and
// the shared page `page`, and returns its exit status and output once it ended.
static struct gkyl_unit_exit_run
gkyl_unit_exit_child_run(const char *test, int mode, struct gkyl_unit_exit_page page)
{
  extern char **environ;
  const int page_fd = page.fd;
  char setting[64];
  snprintf(setting, sizeof(setting), "%s=%d:%d", GKYL_UNIT_EXIT_CHILD_ENV, mode, page_fd);
  // The child's environment: the parent's plus the setting (built before fork, as only
  // async-signal-safe calls may follow it in the child).
  size_t nenv = 0;
  while (environ[nenv] != 0) {
    ++nenv;
  }
  char **envp = malloc((nenv + 2) * sizeof(char *));
  memcpy(envp, environ, nenv * sizeof(char *));
  envp[nenv] = setting;
  envp[nenv + 1] = 0;
  char *argv[] = {"/proc/self/exe", (char *)test, "--no-exec", 0};

  int pipe_fds[2];
  if (pipe(pipe_fds) != 0) {
    perror("gkyl_unit_exit_child_run");
    exit(EXIT_FAILURE);
  }
  fflush(stdout);
  fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    fcntl(page_fd, F_SETFD, 0); // keep the page across exec
    dup2(pipe_fds[1], STDOUT_FILENO);
    dup2(pipe_fds[1], STDERR_FILENO);
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    execve(argv[0], argv, envp);
    _exit(127);
  }
  close(pipe_fds[1]);
  free(envp);

  struct gkyl_unit_exit_run run;
  size_t used = 0;
  char chunk[4096];
  ssize_t got;
  // Read to the end even past a full buffer, so that the child never blocks on a full pipe.
  while ((got = read(pipe_fds[0], chunk, sizeof(chunk))) > 0) {
    size_t take = (size_t)got;
    if (take > sizeof(run.output) - 1 - used) {
      take = sizeof(run.output) - 1 - used;
    }
    memcpy(run.output + used, chunk, take);
    used += take;
  }
  run.output[used] = '\0';
  close(pipe_fds[0]);
  if (pid < 0 || waitpid(pid, &run.status, 0) != pid) {
    perror("gkyl_unit_exit_child_run");
    exit(EXIT_FAILURE);
  }
  return run;
}

// In a child started by gkyl_unit_exit_child_run: maps and registers the shared page, sets *child
// and returns true. In any other process: returns false.
static bool
gkyl_unit_exit_child_of(struct gkyl_unit_exit_child *child)
{
  const char *setting = getenv(GKYL_UNIT_EXIT_CHILD_ENV);
  int page_fd;
  if (setting == 0 || sscanf(setting, "%d:%d", &child->mode, &page_fd) != 2) {
    return false;
  }
  child->page = mmap(0, GKYL_UNIT_EXIT_PAGE_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, page_fd, 0);
  if (child->page == MAP_FAILED) {
    perror("gkyl_unit_exit_child_of");
    exit(EXIT_FAILURE);
  }
  checkCuda(cudaHostRegister(
    child->page, GKYL_UNIT_EXIT_PAGE_BYTES, cudaHostRegisterMapped | cudaHostRegisterPortable
  ));
  checkCuda(cudaHostGetDevicePointer(&child->page_dev, child->page, 0));
  return true;
}

// In the child, after a library call that returned: unregisters and unmaps the shared page.
static void
gkyl_unit_exit_child_release(struct gkyl_unit_exit_child *child)
{
  checkCuda(cudaHostUnregister(child->page));
  munmap(child->page, GKYL_UNIT_EXIT_PAGE_BYTES);
}

// True when the child exited (not killed by a signal) with exit status `code`.
static bool
gkyl_unit_exit_status_is(const struct gkyl_unit_exit_run *run, int code)
{
  return WIFEXITED(run->status) && WEXITSTATUS(run->status) == code;
}

// Line number in the checkCuda diagnostic (gkyl_util.h: "CUDA error: <message> (code=<code>)
// \"<expression>\" at <path>:<line>") that run printed for error `code` and expression `expr` at a
// path ending in `file`, or 0 when it printed none.
static int
gkyl_unit_exit_check_cuda_line(
  const struct gkyl_unit_exit_run *run, int code, const char *expr, const char *file
)
{
  char tail[512];
  snprintf(tail, sizeof(tail), " (code=%d)  \"%s\" at ", code, expr);
  const size_t file_len = strlen(file);
  for (const char *diag = strstr(run->output, "CUDA error: "); diag != 0;
       diag = strstr(diag + 1, "CUDA error: ")) {
    const char *end = strchr(diag, '\n');
    const char *at = strstr(diag, tail);
    if (at == 0 || (end != 0 && at > end)) {
      continue;
    }
    const char *path = at + strlen(tail), *colon = strchr(path, ':');
    if (colon != 0 && (size_t)(colon - path) >= file_len &&
        strncmp(colon - file_len, file, file_len) == 0) {
      return atoi(colon + 1);
    }
  }
  return 0;
}
