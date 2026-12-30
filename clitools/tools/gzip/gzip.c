/* gzip - compress or expand files. */
#include <ct_gzip_impl.h>

int main(int argc, char** argv) {
	gzip_prog_name = "gzip";
	return ct_gzip_main(argc, argv, 0);
}
