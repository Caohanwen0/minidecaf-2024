
#include <stdio.h>
extern int main();
int _start() {
    int result = main();
    printf("Result: %d\n", result);
    return result;
}
