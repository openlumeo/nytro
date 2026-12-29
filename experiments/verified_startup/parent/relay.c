#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <spawn.h>

extern char **environ;
#define MAX_LINE 4096
#define MAX_TOTAL 8192

static int64_t mono_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return -1;
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static int pidfd_open_local(pid_t pid) {
#ifdef SYS_pidfd_open
    return (int)syscall(SYS_pidfd_open, pid, 0);
#else
    (void)pid; errno=ENOSYS; return -1;
#endif
}
static int pidfd_kill_local(int fd, pid_t pid) {
#ifdef SYS_pidfd_send_signal
    if (fd >= 0) return (int)syscall(SYS_pidfd_send_signal, fd, SIGKILL, NULL, 0);
#else
    (void)fd;
#endif
    return kill(pid, SIGKILL);
}
static void failmsg(const char *msg) { dprintf(STDERR_FILENO, "native-relay: %s\n", msg); }
static int write_all(int fd, const char *p, size_t n) {
    while (n) { ssize_t w=write(fd,p,n); if(w<0&&errno==EINTR)continue; if(w<=0)return -1; p+=w; n-=(size_t)w; }
    return 0;
}
static int timeout_ms(int64_t deadline) {
    int64_t r=deadline-mono_ns(); if(r<=0)return 0;
    int64_t m=(r+999999)/1000000; return m>2147483647?2147483647:(int)m;
}
int main(int argc, char **argv) {
    if (argc < 4 || strcmp(argv[1], "--timeout-ms") != 0) { failmsg("usage: relay --timeout-ms N -- COMMAND [ARG ...]"); return 2; }
    char *end=NULL; errno=0; long ms=strtol(argv[2], &end, 10);
    if(errno || !end || *end || ms<1 || ms>2147483 || strcmp(argv[3], "--") || argc<5) { failmsg("invalid timeout or command"); return 2; }
    struct sigaction sa; if(sigaction(SIGCHLD,NULL,&sa)<0){perror("sigaction");return 2;}
    if(sa.sa_handler!=SIG_DFL || (sa.sa_flags&SA_NOCLDWAIT)){failmsg("default SIGCHLD and exclusive child wait required");return 2;}
    int64_t start=mono_ns(); if(start<0){perror("clock_gettime");return 2;} int64_t deadline=start+(int64_t)ms*1000000;
    int p[2]={-1,-1}, pfd=-1, live=0, status=0; pid_t pid=-1;
    posix_spawn_file_actions_t fa; int fa_ok=0; int rc=1;
    if(pipe2(p,O_CLOEXEC)<0){perror("pipe2");goto done;}
    int e=posix_spawn_file_actions_init(&fa); if(e){errno=e;perror("spawn actions");goto done;} fa_ok=1;
    e=posix_spawn_file_actions_addclose(&fa,p[0]);
    if(!e)e=posix_spawn_file_actions_adddup2(&fa,p[1],STDOUT_FILENO);
#if defined(__GLIBC__)
    if(!e)e=posix_spawn_file_actions_addclosefrom_np(&fa,3);
#else
    e=ENOTSUP;
#endif
    if(e){errno=e;perror("spawn actions");goto done;}
    e=posix_spawn(&pid,argv[4],&fa,NULL,&argv[4],environ);
    if(e){errno=e;perror("posix_spawn");goto done;} live=1;
    posix_spawn_file_actions_destroy(&fa);fa_ok=0; close(p[1]);p[1]=-1;
    pfd=pidfd_open_local(pid); if(pfd<0){perror("pidfd_open");goto cleanup;}
    char line[MAX_LINE]; size_t used=0, total=0; int lines=0, done_seen=0;
    while(!done_seen){
        struct pollfd fds[2]={{.fd=p[0],.events=POLLIN|POLLHUP|POLLERR},{.fd=pfd,.events=POLLIN}};
        int pr=poll(fds,2,timeout_ms(deadline)); if(pr<0&&errno==EINTR)continue;
        if(pr==0){failmsg("child deadline exceeded");goto cleanup;} if(pr<0){perror("poll");goto cleanup;}
        if(!(fds[0].revents&(POLLIN|POLLHUP|POLLERR))){failmsg("child exited without protocol output");goto cleanup;}
        char chunk[1024]; ssize_t n=read(p[0],chunk,sizeof(chunk));
        if(n<0&&errno==EINTR) continue;
        if(n<0){perror("read child");goto cleanup;}
        if(n==0){failmsg("child closed stdout before DONE");goto cleanup;}
        if(total+(size_t)n>MAX_TOTAL){failmsg("child output limit exceeded");goto cleanup;} total+=(size_t)n;
        for(ssize_t i=0;i<n;i++){
            if(used>=MAX_LINE){failmsg("child line limit exceeded");goto cleanup;}
            line[used++]=chunk[i];
            if(chunk[i]!='\n')continue;
            if(lines==0){
                if(used<20 || memcmp(line,"{\"event\":\"READY\"",16)!=0){failmsg("invalid READY record");goto cleanup;}
            } else if(lines==1){
                static const char expected[]="{\"event\":\"DONE\",\"parity\":true}\n";
                if(used!=sizeof(expected)-1 || memcmp(line,expected,sizeof(expected)-1)){failmsg("invalid DONE record");goto cleanup;}
                done_seen=1;
            } else { failmsg("extra protocol record");goto cleanup; }
            if(lines==0){int64_t ready=mono_ns();if(ready<0){perror("clock_gettime");goto cleanup;}dprintf(STDERR_FILENO,"NATIVE_RELAY_READY_US=%.3f\n",(ready-start)/1000.0);}
            if(write_all(STDOUT_FILENO,line,used)<0){failmsg("parent output closed");goto cleanup;}
            lines++; used=0;
        }
    }
    if(used){failmsg("trailing child output");goto cleanup;}
    // Drain/require EOF while the deadline still applies, then require exit 0.
    for(;;){
        if(timeout_ms(deadline)==0){failmsg("child deadline exceeded after DONE");goto cleanup;}
        struct pollfd fds[2]={{.fd=p[0],.events=POLLIN|POLLHUP|POLLERR},{.fd=pfd,.events=POLLIN}};
        int pr=poll(fds,2,timeout_ms(deadline));if(pr<0&&errno==EINTR)continue;
        if(pr<=0){failmsg(pr==0?"child deadline exceeded after DONE":"poll failed");goto cleanup;}
        if(fds[0].revents&POLLIN){char c;ssize_t n=read(p[0],&c,1);if(n>0){failmsg("extra child output");goto cleanup;}if(n<0&&errno!=EINTR){perror("read");goto cleanup;}}
        if(fds[0].revents&POLLHUP)break;
    }
    if(timeout_ms(deadline)==0){failmsg("child deadline exceeded");goto cleanup;}
    do {if(timeout_ms(deadline)==0){failmsg("child deadline exceeded while reaping");goto cleanup;}pid_t w=waitpid(pid,&status,WNOHANG);if(w==pid){live=0;break;}if(w<0&&errno!=EINTR){perror("waitpid");goto cleanup;}if(w==0){struct pollfd f={.fd=pfd,.events=POLLIN};int pr=poll(&f,1,timeout_ms(deadline));if(pr==0){failmsg("child deadline exceeded");goto cleanup;}if(pr<0&&errno!=EINTR){perror("poll pidfd");goto cleanup;}}}while(live);
    if(!WIFEXITED(status)||WEXITSTATUS(status)!=0){failmsg("child exited unsuccessfully");goto done;}
    rc=0; goto done;
cleanup:
    if(live){
        pid_t w; do { w=waitpid(pid,&status,WNOHANG); } while(w<0&&errno==EINTR);
        if(w==0){(void)pidfd_kill_local(pfd,pid);while(waitpid(pid,&status,0)<0&&errno==EINTR){}}
        live=0;
    }
done:
    if(fa_ok) posix_spawn_file_actions_destroy(&fa);
    if(p[0]>=0) close(p[0]);
    if(p[1]>=0) close(p[1]);
    if(pfd>=0) close(pfd);
    return rc;
}
