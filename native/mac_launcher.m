#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Run in the bundle's native process so Finder and the Dock use RayLab's identity.
int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *resources = NSBundle.mainBundle.resourcePath;
        NSString *home = [resources stringByAppendingPathComponent:@"python"];
        NSString *lib = [home stringByAppendingPathComponent:@"lib/libpython3.12.dylib"];
        NSString *mainFile = [resources stringByAppendingPathComponent:@"app/boot.py"];
        NSString *plugins = [home stringByAppendingPathComponent:
            @"lib/python3.12/site-packages/PyQt5/Qt5/plugins"];
        setenv("PYTHONHOME", home.fileSystemRepresentation, 1);
        setenv("QT_PLUGIN_PATH", plugins.fileSystemRepresentation, 1);
        unsetenv("PYTHONPATH");
        unsetenv("PYTHONEXECUTABLE");
        unsetenv("__PYVENV_LAUNCHER__");
        unsetenv("QT_QPA_PLATFORM_PLUGIN_PATH");
        if (!getenv("RAYLAB_USER_DIR")) {
            NSString *base = [NSHomeDirectory() stringByAppendingPathComponent:
                @"Library/Application Support/RayLab"];
            setenv("RAYLAB_USER_DIR", base.fileSystemRepresentation, 1);
        }
        void *runtime = dlopen(lib.fileSystemRepresentation, RTLD_NOW | RTLD_GLOBAL);
        if (!runtime) {
            fprintf(stderr, "Cannot load RayLab runtime: %s\n", dlerror());
            return 1;
        }
        int (*run)(int, char **) = (int (*)(int, char **))dlsym(runtime, "Py_BytesMain");
        if (!run) return 2;
        char *args[] = {argv[0], "-s", "-B", "-X", "utf8",
                        (char *)mainFile.fileSystemRepresentation, NULL, NULL};
        if (argc == 2 && (!strcmp(argv[1], "--self-test") || !strcmp(argv[1], "--metal-self-test")))
            args[6] = argv[1];
        return run(args[6] ? 7 : 6, args);
    }
}
