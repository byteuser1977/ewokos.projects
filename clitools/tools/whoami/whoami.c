/* whoami - print effective user name. */
#include <clitools.h>
#include <unistd.h>
#include <pwd.h>
#ifdef __ewokos__
#include <ewoksys/session.h>
#endif

static const char* prog = "whoami";

int main(int argc, char** argv) {
	int i;
	for(i = 1; i < argc; i++) {
		if(strcmp(argv[i], "--help") == 0) {
			printf("Usage: whoami [OPTION]...\nPrint the user name associated with the current effective user ID.\n");
			return 0;
		}
		if(strcmp(argv[i], "--version") == 0) {
			printf("whoami (EwokOS clitools) 1.0\n");
			return 0;
		}
		fprintf(stderr, "%s: extra operand '%s'\n", prog, argv[i]);
		return 2;
	}
	uid_t uid = geteuid();
	struct passwd* pw = getpwuid(uid);
	if(pw != NULL && pw->pw_name != NULL && pw->pw_name[0] != 0) {
		printf("%s\n", pw->pw_name);
		return 0;
	}
#ifdef __ewokos__
	session_info_t sinfo;
	if(session_get_by_uid((int32_t)uid, &sinfo) == 0 && sinfo.user[0] != 0) {
		printf("%s\n", sinfo.user);
		return 0;
	}
#endif
	const char* user = getenv("USER");
	if(user == NULL || user[0] == 0) user = getenv("LOGNAME");
	if(user != NULL && user[0] != 0) {
		printf("%s\n", user);
		return 0;
	}
	fprintf(stderr, "%s: cannot find name for user ID %u\n", prog, (unsigned)uid);
	return 1;
}
