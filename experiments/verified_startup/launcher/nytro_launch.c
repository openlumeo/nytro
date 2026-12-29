#define _GNU_SOURCE
#include <Python.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <spawn.h>

extern char **environ;

static double now_monotonic(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return -1.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int pidfd_open_local(pid_t pid) {
#ifdef SYS_pidfd_open
    return (int)syscall(SYS_pidfd_open, pid, 0);
#else
    errno = ENOSYS;
    return -1;
#endif
}

static int pidfd_signal_local(int fd, int sig) {
#ifdef SYS_pidfd_send_signal
    return (int)syscall(SYS_pidfd_send_signal, fd, sig, NULL, 0);
#else
    errno = ENOSYS;
    return -1;
#endif
}

static PyObject *run_checker(PyObject *self, PyObject *args) {
    (void)self;
    const char *checker = NULL, *bundle = NULL;
    double timeout = 0.0;
    if (!PyArg_ParseTuple(args, "ssd:run", &checker, &bundle, &timeout)) return NULL;
    if (!checker[0] || !bundle[0] || !(timeout > 0.0) || timeout > 2147483.0) {
        PyErr_SetString(PyExc_ValueError, "checker, bundle and positive bounded timeout required");
        return NULL;
    }
    if (strchr(checker, '\n') || strchr(bundle, '\n')) {
        PyErr_SetString(PyExc_ValueError, "newline in executable path");
        return NULL;
    }

    double begin = now_monotonic();
    if (begin < 0) { PyErr_SetFromErrno(PyExc_OSError); return NULL; }
    double deadline = begin + timeout;
    struct sigaction sa;
    if (sigaction(SIGCHLD, NULL, &sa) != 0) { PyErr_SetFromErrno(PyExc_OSError); return NULL; }
    if (sa.sa_handler != SIG_DFL || (sa.sa_flags & SA_NOCLDWAIT)) { PyErr_SetString(PyExc_RuntimeError, "checker requires default SIGCHLD handling"); return NULL; }
    int pipes[2] = {-1, -1}, pfd = -1, status = 0, e = 0;
    pid_t pid = -1, reaped = -1;
    int child_live = 0;
    posix_spawn_file_actions_t actions;
    int actions_ready = 0;
    if (pipe2(pipes, O_CLOEXEC | O_NONBLOCK) < 0) {
        PyErr_SetFromErrno(PyExc_OSError);
        return NULL;
    }
    // Parent writer must be blocking for the checker. The checker receives a
    // dup2'd stdout/stderr descriptor with O_NONBLOCK cleared explicitly.
    int fl = fcntl(pipes[1], F_GETFL);
    if (fl < 0 || fcntl(pipes[1], F_SETFL, fl & ~O_NONBLOCK) < 0) goto os_fail;
    if (posix_spawn_file_actions_init(&actions) != 0) goto spawn_fail;
    actions_ready = 1;
    e = posix_spawn_file_actions_addclose(&actions, pipes[0]);
    if (!e) e = posix_spawn_file_actions_adddup2(&actions, pipes[1], STDOUT_FILENO);
    if (!e) e = posix_spawn_file_actions_adddup2(&actions, pipes[1], STDERR_FILENO);
#if defined(__GLIBC__) && defined(POSIX_SPAWN_CLOEXEC_DEFAULT)
    // not used; Linux glibc has addclosefrom_np below.
#endif
#if defined(__GLIBC__)
    if (!e) e = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#else
    e = ENOTSUP;
#endif
    if (e) { errno = e; goto spawn_fail; }

    char *const argv[] = {(char *)checker, (char *)"--bundle", (char *)bundle, NULL};
    char *const envp[] = {(char *)"PATH=/usr/local/bin:/usr/bin:/bin",
                          (char *)"LANG=C.UTF-8", (char *)"LC_ALL=C.UTF-8", NULL};
    e = posix_spawn(&pid, checker, &actions, NULL, argv, envp);
    posix_spawn_file_actions_destroy(&actions);
    actions_ready = 0;
    if (e) { errno = e; goto os_fail; }
    child_live = 1;
    close(pipes[1]); pipes[1] = -1;

    pfd = pidfd_open_local(pid);
    if (pfd < 0) goto os_fail;
    int poll_result = -1;
    struct pollfd descriptor = {.fd = pfd, .events = POLLIN};
    Py_BEGIN_ALLOW_THREADS
    for (;;) {
        double current = now_monotonic();
        if (current < 0) { poll_result = -2; break; }
        double remain = deadline - current;
        if (remain <= 0) { poll_result = 0; break; }
        int ms = (int)(remain * 1000.0);
        if ((double)ms < remain * 1000.0) ms++;
        if (ms < 1) ms = 1;
        poll_result = poll(&descriptor, 1, ms);
        if (poll_result < 0 && errno == EINTR) continue;
        break;
    }
    Py_END_ALLOW_THREADS
    if (poll_result == 0) {
        PyErr_SetString(PyExc_TimeoutError, "nytro-check timed out");
        goto cleanup;
    }
    if (poll_result == -2) goto os_fail;
    if (poll_result < 0) goto os_fail;
    double observed = now_monotonic();
    if (observed < 0) goto os_fail;
    if (observed > deadline) {
        PyErr_SetString(PyExc_TimeoutError, "nytro-check timed out");
        goto cleanup;
    }

    // Exclusive direct-child waiter is part of the API contract.
    int wait_errno = 0;
    Py_BEGIN_ALLOW_THREADS
    do { reaped = waitpid(pid, &status, WNOHANG); } while (reaped < 0 && errno == EINTR);
    wait_errno = errno;
    Py_END_ALLOW_THREADS
    if (reaped != pid) {
        if (reaped == 0) PyErr_SetString(PyExc_RuntimeError, "unexpected pidfd readiness");
        else if (wait_errno == ECHILD) PyErr_SetString(PyExc_ChildProcessError, "checker child was reaped elsewhere");
        else { errno = wait_errno; PyErr_SetFromErrno(PyExc_OSError); }
        if (reaped < 0 && wait_errno == ECHILD) child_live = 0;
        goto cleanup;
    }
    child_live = 0;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        PyErr_Format(PyExc_RuntimeError, "nytro-check failed with wait status %d", status);
        goto cleanup;
    }

    unsigned char output[4097];
    size_t used = 0;
    for (;;) {
        ssize_t n = read(pipes[0], output + used, sizeof(output) - used);
        if (n > 0) {
            used += (size_t)n;
            if (used == sizeof(output)) {
                PyErr_SetString(PyExc_ValueError, "oversized nytro-check response");
                goto cleanup;
            }
            continue;
        }
        if (n == 0) break;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            PyErr_SetString(PyExc_RuntimeError, "checker output pipe did not close");
            goto cleanup;
        }
        PyErr_SetFromErrno(PyExc_OSError);
        goto cleanup;
    }
    {
        double completed = now_monotonic();
        if (completed < 0) goto os_fail;
        if (completed > deadline) {
            PyErr_SetString(PyExc_TimeoutError, "nytro-check timed out");
            goto cleanup;
        }
        PyObject *result = PyBytes_FromStringAndSize((const char *)output, (Py_ssize_t)used);
        close(pipes[0]); close(pfd);
        return result;
    }

cleanup:
    if (child_live) {
        if (pfd >= 0) {
            if (pidfd_signal_local(pfd, SIGKILL) < 0 && errno != ESRCH)
                (void)kill(pid, SIGKILL);
        } else {
            // Exclusive unreaped direct-child PID cannot yet be reused.
            (void)kill(pid, SIGKILL);
        }
        Py_BEGIN_ALLOW_THREADS
        do { reaped = waitpid(pid, &status, 0); } while (reaped < 0 && errno == EINTR);
        Py_END_ALLOW_THREADS
        child_live = 0;
    }
    if (pipes[0] >= 0) close(pipes[0]);
    if (pipes[1] >= 0) close(pipes[1]);
    if (pfd >= 0) close(pfd);
    return NULL;

spawn_fail:
    if (actions_ready) posix_spawn_file_actions_destroy(&actions);
    errno = e ? e : errno;
os_fail:
    {
        int saved = errno;
        if (child_live) {
            if (pfd >= 0) {
                if (pidfd_signal_local(pfd, SIGKILL) < 0 && errno != ESRCH)
                    (void)kill(pid, SIGKILL);
            } else {
                pid_t state;
                do { state = waitpid(pid, &status, WNOHANG); } while (state < 0 && errno == EINTR);
                if (state == 0) (void)kill(pid, SIGKILL);
                else if (state == pid) child_live = 0;
            }
            if (child_live) while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        }
        if (pipes[0] >= 0) close(pipes[0]);
        if (pipes[1] >= 0) close(pipes[1]);
        if (pfd >= 0) close(pfd);
        errno = saved;
        PyErr_SetFromErrno(PyExc_OSError);
        return NULL;
    }
}

static PyMethodDef methods[] = {
    {"run", run_checker, METH_VARARGS, "Run one independent Nytro checker with pidfd deadline and bounded response."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = { .m_base = PyModuleDef_HEAD_INIT, .m_name = "_nytro_launch", .m_size = -1, .m_methods = methods };
PyMODINIT_FUNC PyInit__nytro_launch(void) { return PyModule_Create(&module); }
