// Compile: gcc -O2 -Wall -Wextra -Werror -std=gnu11 -o bench bench.c
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if !(defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34)))
#include <dirent.h>
#endif

#ifndef SYS_pidfd_send_signal
#define SYS_pidfd_send_signal 424
#endif

#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif

#define READY_STR "READY\n"
#define READY_LEN 6U
#define EXPECTED_STR "READY\nDONE 14\n"
#define EXPECTED_LEN 14U
#define DEADLINE_NS 3000000000LL

static const char *path_basename(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static bool parse_u64(const char *s, uint64_t *out, uint64_t min_val) {
    if (!s || s[0] < '0' || s[0] > '9') {
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || (uint64_t)val < min_val) {
        return false;
    }
    *out = (uint64_t)val;
    return true;
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static size_t rand_bound(uint64_t *state, size_t bound) {
    uint64_t b = (uint64_t)bound;
    uint64_t threshold = (uint64_t)(0ULL - b) % b;
    for (;;) {
        uint64_t r = splitmix64(state);
        if (r >= threshold) {
            return (size_t)(r % b);
        }
    }
}

static int64_t timespec_diff_ns(const struct timespec *a, const struct timespec *b) {
    return (int64_t)(a->tv_sec - b->tv_sec) * 1000000000LL +
           (int64_t)(a->tv_nsec - b->tv_nsec);
}

static int ensure_std_fds(void) {
    for (int fd = 0; fd <= 2; fd++) {
        if (fcntl(fd, F_GETFD) == -1) {
            if (errno != EBADF) {
                return -1;
            }
            if (fd == STDOUT_FILENO) {
                errno = EBADF;
                return -1;
            }
            int flags = (fd == STDIN_FILENO) ? O_RDONLY : O_WRONLY;
            int nfd = open("/dev/null", flags);
            if (nfd < 0) {
                return -1;
            }
            if (nfd != fd) {
                int drc = dup2(nfd, fd);
                close(nfd);
                if (drc < 0) {
                    return -1;
                }
            }
        }
    }
    return 0;
}

static int add_closefrom_action(posix_spawn_file_actions_t *actions, int lowfd) {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    return posix_spawn_file_actions_addclosefrom_np(actions, lowfd);
#else
    DIR *dir = opendir("/proc/self/fd");
    if (dir) {
        int dfd = dirfd(dir);
        struct dirent *ent;
        int rc = 0;
        while ((ent = readdir(dir)) != NULL) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') {
                continue;
            }
            char *end = NULL;
            long fd = strtol(ent->d_name, &end, 10);
            if (end && *end == '\0' && fd >= lowfd && fd != dfd && fd <= INT_MAX) {
                rc = posix_spawn_file_actions_addclose(actions, (int)fd);
                if (rc != 0) {
                    break;
                }
            }
        }
        closedir(dir);
        return rc;
    }
    long maxfd = sysconf(_SC_OPEN_MAX);
    if (maxfd < 0 || maxfd > 65536) {
        maxfd = 65536;
    }
    for (int fd = lowfd; fd < (int)maxfd; fd++) {
        int rc = posix_spawn_file_actions_addclose(actions, fd);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
#endif
}

static int reap_child(pid_t pid, int *status_out) {
    int status = 0;
    for (;;) {
        pid_t w = waitpid(pid, &status, 0);
        if (w == pid) {
            if (status_out) {
                *status_out = status;
            }
            return 0;
        }
        if (w < 0 && errno == EINTR) {
            continue;
        }
        return -1;
    }
}

static void kill_and_reap(pid_t pid, int pidfd) {
    if (pidfd >= 0) {
        if (syscall(SYS_pidfd_send_signal, pidfd, SIGKILL, NULL, 0) != 0 && errno == ENOSYS) {
            kill(pid, SIGKILL);
        }
    } else {
        kill(pid, SIGKILL);
    }
    (void)reap_child(pid, NULL);
}

static int run_sample(const char *arm_path, const char *arm_base, uint64_t batch, uint64_t round) {
    struct timespec t_start, t_ready = {0}, t_exit = {0};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t_start) != 0) {
        perror("clock_gettime");
        return -1;
    }

    struct timespec t_deadline = {
        .tv_sec = t_start.tv_sec + (DEADLINE_NS / 1000000000LL),
        .tv_nsec = t_start.tv_nsec + (DEADLINE_NS % 1000000000LL),
    };
    if (t_deadline.tv_nsec >= 1000000000L) {
        t_deadline.tv_sec += 1;
        t_deadline.tv_nsec -= 1000000000L;
    }

    int pipefd[2] = {-1, -1};
    if (pipe2(pipefd, O_CLOEXEC) != 0) {
        perror("pipe2");
        return -1;
    }
    if (pipefd[0] < 3 || pipefd[1] < 3) {
        fprintf(stderr, "unexpected low pipe fd\n");
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }

    int fl = fcntl(pipefd[0], F_GETFL);
    if (fl < 0 || fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK) != 0) {
        perror("fcntl(O_NONBLOCK)");
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }

    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    if (rc != 0) {
        fprintf(stderr, "posix_spawn_file_actions_init: %s\n", strerror(rc));
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }

    rc = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (rc == 0) {
        rc = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    }
    if (rc == 0) {
        rc = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
    }
    if (rc == 0) {
        rc = add_closefrom_action(&actions, 3);
    }
    if (rc != 0) {
        fprintf(stderr, "posix_spawn_file_actions: %s\n", strerror(rc));
        posix_spawn_file_actions_destroy(&actions);
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }

    char *child_argv[] = {(char *)arm_path, NULL};
    static char *const child_env[] = {"PATH=/usr/bin:/bin", "LC_ALL=C", NULL};
    pid_t pid = -1;
    rc = posix_spawn(&pid, arm_path, &actions, NULL, child_argv, child_env);
    posix_spawn_file_actions_destroy(&actions);
    close(pipefd[1]);
    pipefd[1] = -1;
    if (rc != 0) {
        fprintf(stderr, "posix_spawn(%s): %s\n", arm_path, strerror(rc));
        close(pipefd[0]);
        return -1;
    }

    int pidfd = (int)syscall(SYS_pidfd_open, pid, 0);
    if (pidfd < 0) {
        perror("pidfd_open");
        kill_and_reap(pid, -1);
        close(pipefd[0]);
        return -1;
    }

    size_t total_read = 0;
    bool saw_ready = false;
    bool pipe_eof = false;
    bool child_reaped = false;
    int exit_status = 0;

    while (!pipe_eof || !child_reaped) {
        struct timespec now;
        if (clock_gettime(CLOCK_MONOTONIC_RAW, &now) != 0) {
            perror("clock_gettime");
            goto fail_kill;
        }
        int64_t rem_ns = timespec_diff_ns(&t_deadline, &now);
        if (rem_ns <= 0) {
            fprintf(stderr, "timeout (3s) waiting for %s (pid=%ld)\n", arm_base, (long)pid);
            goto fail_kill;
        }

        struct timespec timeout_ts = {
            .tv_sec = (time_t)(rem_ns / 1000000000LL),
            .tv_nsec = (long)(rem_ns % 1000000000LL),
        };

        struct pollfd pfds[2];
        nfds_t nfds = 0;
        int pipe_idx = -1;
        int pid_idx = -1;

        if (!pipe_eof) {
            pipe_idx = (int)nfds;
            pfds[nfds++] = (struct pollfd){.fd = pipefd[0], .events = POLLIN, .revents = 0};
        }
        if (!child_reaped) {
            pid_idx = (int)nfds;
            pfds[nfds++] = (struct pollfd){.fd = pidfd, .events = POLLIN, .revents = 0};
        }

        int pr = ppoll(pfds, nfds, &timeout_ts, NULL);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            perror("ppoll");
            goto fail_kill;
        }
        if (pr == 0) {
            fprintf(stderr, "timeout (3s) waiting for %s (pid=%ld)\n", arm_base, (long)pid);
            goto fail_kill;
        }

        if (pipe_idx >= 0) {
            short rev = pfds[pipe_idx].revents;
            if (rev & POLLNVAL) {
                fprintf(stderr, "pipe POLLNVAL for %s (pid=%ld)\n", arm_base, (long)pid);
                goto fail_kill;
            }
            if (rev & (POLLIN | POLLHUP | POLLERR)) {
                for (;;) {
                    char chunk[64];
                    ssize_t n = read(pipefd[0], chunk, sizeof(chunk));
                    if (n > 0) {
                        if (total_read + (size_t)n > EXPECTED_LEN ||
                            memcmp(EXPECTED_STR + total_read, chunk, (size_t)n) != 0) {
                            fprintf(stderr, "protocol mismatch from %s (pid=%ld)\n",
                                    arm_base, (long)pid);
                            goto fail_kill;
                        }
                        total_read += (size_t)n;
                        if (!saw_ready && total_read >= READY_LEN) {
                            if (clock_gettime(CLOCK_MONOTONIC_RAW, &t_ready) != 0) {
                                perror("clock_gettime");
                                goto fail_kill;
                            }
                            saw_ready = true;
                        }
                    } else if (n == 0) {
                        if (total_read != EXPECTED_LEN) {
                            fprintf(stderr,
                                    "unexpected EOF (%zu/%u bytes) from %s (pid=%ld)\n",
                                    total_read, EXPECTED_LEN, arm_base, (long)pid);
                            goto fail_kill;
                        }
                        pipe_eof = true;
                        close(pipefd[0]);
                        pipefd[0] = -1;
                        break;
                    } else {
                        if (errno == EINTR) {
                            continue;
                        }
                        if (errno == EAGAIN || errno == EWOULDBLOCK) {
                            break;
                        }
                        perror("read(pipe)");
                        goto fail_kill;
                    }
                }
            }
        }

        if (pid_idx >= 0) {
            short rev = pfds[pid_idx].revents;
            if (rev & POLLNVAL) {
                fprintf(stderr, "pidfd POLLNVAL for %s (pid=%ld)\n", arm_base, (long)pid);
                goto fail_kill;
            }
            if (rev & (POLLIN | POLLERR | POLLHUP)) {
                if (reap_child(pid, &exit_status) != 0) {
                    perror("waitpid");
                    goto fail_kill;
                }
                if (clock_gettime(CLOCK_MONOTONIC_RAW, &t_exit) != 0) {
                    perror("clock_gettime");
                    child_reaped = true;
                    goto fail_kill;
                }
                child_reaped = true;
                close(pidfd);
                pidfd = -1;
                if (!WIFEXITED(exit_status) || WEXITSTATUS(exit_status) != 0) {
                    if (WIFEXITED(exit_status)) {
                        fprintf(stderr, "%s (pid=%ld) exited with status %d\n",
                                arm_base, (long)pid, WEXITSTATUS(exit_status));
                    } else if (WIFSIGNALED(exit_status)) {
                        fprintf(stderr, "%s (pid=%ld) killed by signal %d\n",
                                arm_base, (long)pid, WTERMSIG(exit_status));
                    } else {
                        fprintf(stderr, "%s (pid=%ld) terminated abnormally\n",
                                arm_base, (long)pid);
                    }
                    goto fail_kill;
                }
            }
        }
    }

    int64_t ns = timespec_diff_ns(&t_ready, &t_start);
    int64_t total_ns = timespec_diff_ns(&t_exit, &t_start);
    if (printf("%s,%llu,%llu,%ld,%lld,%lld\n",
               arm_base,
               (unsigned long long)batch,
               (unsigned long long)round,
               (long)pid,
               (long long)ns,
               (long long)total_ns) < 0) {
        perror("printf");
        return -1;
    }
    return 0;

fail_kill:
    if (!child_reaped) {
        kill_and_reap(pid, pidfd);
    }
    if (pidfd >= 0) {
        close(pidfd);
    }
    if (pipefd[0] >= 0) {
        close(pipefd[0]);
    }
    return -1;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr,
                "Usage: %s BATCHES ROUNDS SEED /absolute/path/to/arm1 [more executable arms]\n",
                argc > 0 ? argv[0] : "./bench");
        return EXIT_FAILURE;
    }

    if (ensure_std_fds() != 0) {
        perror("ensure_std_fds");
        return EXIT_FAILURE;
    }

    uint64_t batches = 0;
    uint64_t rounds = 0;
    uint64_t seed = 0;
    if (!parse_u64(argv[1], &batches, 1) ||
        !parse_u64(argv[2], &rounds, 1) ||
        !parse_u64(argv[3], &seed, 0)) {
        fprintf(stderr, "Invalid BATCHES, ROUNDS, or SEED\n");
        return EXIT_FAILURE;
    }

    size_t n_arms = (size_t)(argc - 4);
    const char **arms = (const char **)&argv[4];
    const char **bases = calloc(n_arms, sizeof(*bases));
    size_t *order = calloc(n_arms, sizeof(*order));
    if (!bases || !order) {
        perror("calloc");
        free(bases);
        free(order);
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < n_arms; i++) {
        const char *p = arms[i];
        if (p[0] != '/') {
            fprintf(stderr, "Arm path must be absolute: %s\n", p);
            free(bases);
            free(order);
            return EXIT_FAILURE;
        }
        const char *base = path_basename(p);
        if (base[0] == '\0') {
            fprintf(stderr, "Invalid arm basename: %s\n", p);
            free(bases);
            free(order);
            return EXIT_FAILURE;
        }
        struct stat st;
        if (stat(p, &st) != 0) {
            fprintf(stderr, "stat(%s): %s\n", p, strerror(errno));
            free(bases);
            free(order);
            return EXIT_FAILURE;
        }
        if (!S_ISREG(st.st_mode)) {
            fprintf(stderr, "Arm is not a regular file: %s\n", p);
            free(bases);
            free(order);
            return EXIT_FAILURE;
        }
        if (access(p, X_OK) != 0) {
            fprintf(stderr, "Arm is not executable (%s): %s\n", p, strerror(errno));
            free(bases);
            free(order);
            return EXIT_FAILURE;
        }
        bases[i] = base;
        order[i] = i;
    }

    if (printf("arm,batch,round,pid,ns,total_ns\n") < 0) {
        perror("printf");
        free(bases);
        free(order);
        return EXIT_FAILURE;
    }

    uint64_t rng = seed;
    for (uint64_t b = 0; b < batches; b++) {
        for (uint64_t r = 0; r < rounds; r++) {
            for (size_t i = n_arms; i > 1; i--) {
                size_t j = rand_bound(&rng, i);
                size_t tmp = order[i - 1];
                order[i - 1] = order[j];
                order[j] = tmp;
            }
            for (size_t k = 0; k < n_arms; k++) {
                size_t idx = order[k];
                if (run_sample(arms[idx], bases[idx], b, r) != 0) {
                    free(bases);
                    free(order);
                    return EXIT_FAILURE;
                }
            }
        }
    }

    if (fflush(stdout) != 0 || ferror(stdout)) {
        perror("stdout");
        free(bases);
        free(order);
        return EXIT_FAILURE;
    }

    free(bases);
    free(order);
    return EXIT_SUCCESS;
}
