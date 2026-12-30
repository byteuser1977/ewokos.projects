/* gunzip - decompress gzip files (gzip -d behavior by default). */
#include <ct_gzip_impl.h>

int main(int argc, char** argv) {
	gzip_prog_name = "gunzip";
	return ct_gzip_main(argc, argv, 1);
}
