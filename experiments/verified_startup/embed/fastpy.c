#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2 || argv[1][0] != '/') {
        fprintf(stderr, "usage: fastpy /absolute/SCRIPT [ARG ...]\n");
        return 2;
    }

    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.isolated = 1;
    config.use_environment = 0;
    config.user_site_directory = 0;
    config.site_import = 0;
    config.write_bytecode = 0;
    config.safe_path = 1;
    config.parse_argv = 0;

    PyStatus status = PyConfig_SetBytesString(&config, &config.program_name,
                                               "/usr/bin/python3.14");
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesString(&config, &config.executable,
                                         "/usr/bin/python3.14");
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesArgv(&config, argc - 1, argv + 1);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesString(&config, &config.run_filename, argv[1]);

    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);

    int result;
    if (PyStatus_Exception(status)) {
        fprintf(stderr, "fastpy: %s\n", status.err_msg ? status.err_msg : "Python initialization failed");
        result = status.exitcode ? status.exitcode : 120;
    } else {
        result = Py_RunMain();
    }
    PyConfig_Clear(&config);
    return result;
}
