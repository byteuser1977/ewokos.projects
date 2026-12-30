/* awk - pattern scanning and processing language (compact POSIX/GNU subset).
   Supports: fields $0..$NF, -F, -v, -f, BEGIN/END, patterns/ranges,
   expressions, variables and arrays, if/while/for/do, print/printf,
   user functions, and common built-ins. */
#include <clitools.h>
#include <ctype.h>
#include <math.h>
#include <regex.h>
#include <errno.h>
#include <stdlib.h>

static const char* prog = "awk";

static void usage(FILE* out) {
	fprintf(out, "Usage: awk [-F fs] [-v var=value] [-f progfile | 'prog'] [file ...]\n");
	fprintf(out, "Pattern scanning and processing language.\n");
	fprintf(out, "  -F fs            set the field separator FS\n");
	fprintf(out, "  -v var=value     assign value to var before program execution\n");
	fprintf(out, "  -f progfile      read program text from progfile (may be repeated)\n");
	fprintf(out, "  --help / --version\n");
}

/* ------------------------------------------------------------------ */
/* Tokens and lexer                                                    */
/* ------------------------------------------------------------------ */
enum TokType { T_EOF = 0, T_SEP, T_NUM, T_STR, T_ID, T_REGEX, T_OP };
enum Op {
	OP_NONE = 0,
	OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_POW,
	OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE,
	OP_AND, OP_OR, OP_NOT, OP_MATCH, OP_NMATCH,
	OP_ASSIGN, OP_ADDEQ, OP_SUBEQ, OP_MULEQ, OP_DIVEQ, OP_MODEQ, OP_POWEQ,
	OP_INC, OP_DEC, OP_QUESTION, OP_COLON, OP_DOLLAR,
	OP_LPAREN, OP_RPAREN, OP_LBRACE, OP_RBRACE, OP_LBRACKET, OP_RBRACKET,
	OP_COMMA, OP_SEMI, OP_GTGT
};

typedef struct {
	int type;
	int op;
	double num;
	char* text;
	int line;
} Tok;

static Tok* toks = NULL;
static int ntoks = 0, cap_toks = 0;
static int lex_line = 1;

static void tok_push(int type, int op, double num, char* text, int line) {
	if(ntoks == cap_toks) {
		cap_toks = cap_toks == 0 ? 512 : cap_toks * 2;
		toks = (Tok*)ct_xrealloc(toks, (size_t)cap_toks * sizeof(Tok));
	}
	toks[ntoks].type = type;
	toks[ntoks].op = op;
	toks[ntoks].num = num;
	toks[ntoks].text = text;
	toks[ntoks].line = line;
	ntoks++;
}

static int kw_expects_expr(const char* s) {
	return strcmp(s, "if") == 0 || strcmp(s, "while") == 0 || strcmp(s, "for") == 0 ||
		strcmp(s, "return") == 0 || strcmp(s, "print") == 0 || strcmp(s, "printf") == 0 ||
		strcmp(s, "in") == 0 || strcmp(s, "else") == 0 || strcmp(s, "do") == 0 ||
		strcmp(s, "delete") == 0;
}

static int lex_program(const char* src) {
	const char* p = src;
	int regex_ok = 1;
	while(*p) {
		if(*p == ' ' || *p == '\t' || *p == '\r') { p++; continue; }
		if(*p == '#') { while(*p && *p != '\n') p++; continue; }
		if(*p == '\\' && p[1] == '\n') { p += 2; lex_line++; continue; }
		if(*p == '\n' || *p == ';') {
			char c = *p++;
			if(c == '\n') { lex_line++; tok_push(T_SEP, OP_NONE, 0, NULL, lex_line); }
			else tok_push(T_OP, OP_SEMI, 0, NULL, lex_line);
			regex_ok = 1;
			continue;
		}
		if(isdigit((unsigned char)*p) || (*p == '.' && isdigit((unsigned char)p[1]))) {
			char* endp;
			double v = strtod(p, &endp);
			tok_push(T_NUM, 0, v, NULL, lex_line);
			p = endp;
			regex_ok = 0;
			continue;
		}
		if(*p == '"') {
			p++;
			CtBuf b;
			ct_buf_init(&b);
			while(*p && *p != '"') {
				if(*p == '\\' && p[1]) {
					p++;
					int c;
					switch(*p) {
						case 'n': c = '\n'; break;
						case 't': c = '\t'; break;
						case 'r': c = '\r'; break;
						case 'b': c = '\b'; break;
						case 'f': c = '\f'; break;
						case 'v': c = '\v'; break;
						case 'a': c = '\a'; break;
						case '\\': c = '\\'; break;
						case '"': c = '"'; break;
						default: c = (unsigned char)*p; break;
					}
					ct_buf_addc(&b, (char)c);
					p++;
				}
				else {
					if(*p == '\n') lex_line++;
					ct_buf_addc(&b, *p++);
				}
			}
			if(*p == '"') p++;
			tok_push(T_STR, 0, 0, b.data, lex_line);
			regex_ok = 0;
			continue;
		}
		if(isalpha((unsigned char)*p) || *p == '_') {
			const char* s = p;
			while(isalnum((unsigned char)*p) || *p == '_') p++;
			char* id = ct_xstrndup(s, (size_t)(p - s));
			tok_push(T_ID, 0, 0, id, lex_line);
			regex_ok = kw_expects_expr(id);
			continue;
		}
		if(*p == '/' && regex_ok) {
			/* regex literal */
			p++;
			CtBuf b;
			ct_buf_init(&b);
			int in_class = 0;
			while(*p) {
				if(*p == '\\' && p[1]) {
					if(p[1] == '/') { ct_buf_addc(&b, '/'); p += 2; continue; }
					ct_buf_addc(&b, *p++);
					ct_buf_addc(&b, *p++);
					continue;
				}
				if(*p == '[') in_class = 1;
				else if(*p == ']') in_class = 0;
				else if(*p == '/' && !in_class) break;
				if(*p == '\n') lex_line++;
				ct_buf_addc(&b, *p++);
			}
			if(*p == '/') p++;
			tok_push(T_REGEX, 0, 0, b.data, lex_line);
			regex_ok = 0;
			continue;
		}
		/* operators */
		int op = OP_NONE;
		int len = 1;
		if(p[0] == '+' && p[1] == '+') { op = OP_INC; len = 2; }
		else if(p[0] == '-' && p[1] == '-') { op = OP_DEC; len = 2; }
		else if(p[0] == '+' && p[1] == '=') { op = OP_ADDEQ; len = 2; }
		else if(p[0] == '-' && p[1] == '=') { op = OP_SUBEQ; len = 2; }
		else if(p[0] == '*' && p[1] == '=') { op = OP_MULEQ; len = 2; }
		else if(p[0] == '/' && p[1] == '=') { op = OP_DIVEQ; len = 2; }
		else if(p[0] == '%' && p[1] == '=') { op = OP_MODEQ; len = 2; }
		else if(p[0] == '^' && p[1] == '=') { op = OP_POWEQ; len = 2; }
		else if(p[0] == '=' && p[1] == '=') { op = OP_EQ; len = 2; }
		else if(p[0] == '!' && p[1] == '=') { op = OP_NE; len = 2; }
		else if(p[0] == '<' && p[1] == '=') { op = OP_LE; len = 2; }
		else if(p[0] == '>' && p[1] == '=') { op = OP_GE; len = 2; }
		else if(p[0] == '>' && p[1] == '>') { op = OP_GTGT; len = 2; }
		else if(p[0] == '&' && p[1] == '&') { op = OP_AND; len = 2; }
		else if(p[0] == '|' && p[1] == '|') { op = OP_OR; len = 2; }
		else if(p[0] == '!' && p[1] == '~') { op = OP_NMATCH; len = 2; }
		else {
			switch(*p) {
				case '+': op = OP_ADD; break;
				case '-': op = OP_SUB; break;
				case '*': op = OP_MUL; break;
				case '/': op = OP_DIV; break;
				case '%': op = OP_MOD; break;
				case '^': op = OP_POW; break;
				case '=': op = OP_ASSIGN; break;
				case '<': op = OP_LT; break;
				case '>': op = OP_GT; break;
				case '!': op = OP_NOT; break;
				case '~': op = OP_MATCH; break;
				case '?': op = OP_QUESTION; break;
				case ':': op = OP_COLON; break;
				case '$': op = OP_DOLLAR; break;
				case '(': op = OP_LPAREN; break;
				case ')': op = OP_RPAREN; break;
				case '{': op = OP_LBRACE; break;
				case '}': op = OP_RBRACE; break;
				case '[': op = OP_LBRACKET; break;
				case ']': op = OP_RBRACKET; break;
				case ',': op = OP_COMMA; break;
				default:
					fprintf(stderr, "%s: syntax error at line %d: unexpected '%c'\n", prog, lex_line, *p);
					return -1;
			}
		}
		tok_push(T_OP, op, 0, NULL, lex_line);
		p += len;
		if(op == OP_INC || op == OP_DEC || op == OP_RPAREN || op == OP_RBRACKET)
			regex_ok = 0;
		else if(op == OP_LPAREN || op == OP_LBRACKET || op == OP_LBRACE)
			regex_ok = 1;
		else
			regex_ok = 1;
	}
	tok_push(T_EOF, 0, 0, NULL, lex_line);
	return 0;
}

/* ------------------------------------------------------------------ */
/* AST                                                                 */
/* ------------------------------------------------------------------ */
enum NodeKind {
	N_NUM, N_STR, N_REGEX, N_VAR, N_FIELD, N_INDEX, N_CALL,
	N_ASSIGN, N_BIN, N_UNARY, N_TERNARY, N_PREINC, N_POSTFIX,
	N_IN, N_BLOCK, N_IF, N_WHILE, N_DO, N_FOR, N_FORIN,
	N_EXPR, N_PRINT, N_PRINTF, N_NEXT, N_EXIT, N_BREAK, N_CONTINUE,
	N_RETURN, N_DELETE, N_NOOP
};

typedef struct Node Node;
struct Node {
	int kind;
	int op;
	double num;
	char* str;
	Node* a;
	Node* b;
	Node* c;
	Node* d;
	Node** list;
	int nlist;
	int redir; /* 0 stdout, 1 >, 2 >> for print */
	int line;
};

static Node* node_new(int kind) {
	Node* n = (Node*)ct_xcalloc(1, sizeof(Node));
	n->kind = kind;
	return n;
}

typedef struct {
	char* name;
	char** params;
	int nparams;
	Node* body;
} Func;

static Func* funcs = NULL;
static int nfuncs = 0;

static int parse_error = 0;
static int parse_i = 0;
static int parse_no_gt = 0;

typedef struct {
	char* name;
	Node* pat1;
	Node* pat2;
	Node* action;
	int kind; /* 0 normal, 1 BEGIN, 2 END */
	int range_active;
} Rule;

static Rule* rules = NULL;
static int nrules = 0;

static Tok* peek(int off) {
	int i = parse_i + off;
	if(i >= ntoks) return &toks[ntoks - 1];
	return &toks[i];
}
static Tok* cur(void) { return peek(0); }

static int is_op(Tok* t, int op) {
	return t->type == T_OP && t->op == op;
}
static int is_kw(Tok* t, const char* kw) {
	return t->type == T_ID && t->text != NULL && strcmp(t->text, kw) == 0;
}
static void skip_seps(void) {
	while(cur()->type == T_SEP || is_op(cur(), OP_SEMI)) parse_i++;
}

static void perr(const char* msg) {
	if(!parse_error)
		fprintf(stderr, "%s: syntax error at line %d: %s\n", prog, cur()->line, msg);
	parse_error = 1;
}
static int expect_op(int op) {
	if(!is_op(cur(), op)) { perr("unexpected token"); return 0; }
	parse_i++;
	return 1;
}

static int can_start_concat(Tok* t) {
	if(t->type == T_NUM || t->type == T_STR || t->type == T_REGEX || t->type == T_ID)
		return !is_kw(t, "in") && !is_kw(t, "else");
	if(t->type == T_OP && (t->op == OP_LPAREN || t->op == OP_DOLLAR))
		return 1;
	return 0;
}

static Node* parse_expr(void);
static Node* parse_stmt(void);

static Node* parse_primary(void) {
	Tok* t = cur();
	if(t->type == T_NUM) {
		Node* n = node_new(N_NUM);
		n->num = t->num;
		n->line = t->line;
		parse_i++;
		return n;
	}
	if(t->type == T_STR) {
		Node* n = node_new(N_STR);
		n->str = ct_xstrdup(t->text);
		n->line = t->line;
		parse_i++;
		return n;
	}
	if(t->type == T_REGEX) {
		Node* n = node_new(N_REGEX);
		n->str = ct_xstrdup(t->text);
		n->line = t->line;
		parse_i++;
		return n;
	}
	if(t->type == T_ID) {
		char* name = ct_xstrdup(t->text);
		int line = t->line;
		parse_i++;
		if(is_op(cur(), OP_LPAREN)) {
			parse_i++;
			Node* n = node_new(N_CALL);
			n->str = name;
			n->line = line;
			if(!is_op(cur(), OP_RPAREN)) {
				for(;;) {
					Node* arg = parse_expr();
					n->list = (Node**)ct_xrealloc(n->list, (size_t)(n->nlist + 1) * sizeof(Node*));
					n->list[n->nlist++] = arg;
					if(is_op(cur(), OP_COMMA)) { parse_i++; continue; }
					break;
				}
			}
			expect_op(OP_RPAREN);
			return n;
		}
		if(is_op(cur(), OP_LBRACKET)) {
			parse_i++;
			Node* n = node_new(N_INDEX);
			n->str = name;
			n->line = line;
			Node* first = parse_expr();
			n->a = first;
			if(is_op(cur(), OP_COMMA)) {
				parse_i++;
				n->b = parse_expr();
			}
			expect_op(OP_RBRACKET);
			return n;
		}
		Node* n = node_new(N_VAR);
		n->str = name;
		n->line = line;
		return n;
	}
	if(is_op(t, OP_DOLLAR)) {
		parse_i++;
		Node* n = node_new(N_FIELD);
		n->line = t->line;
		n->a = parse_primary();
		return n;
	}
	if(is_op(t, OP_LPAREN)) {
		parse_i++;
		int save = parse_no_gt;
		parse_no_gt = 0;
		Node* inner = parse_expr();
		parse_no_gt = save;
		expect_op(OP_RPAREN);
		return inner;
	}
	perr("expected expression");
	parse_i++;
	Node* n = node_new(N_NOOP);
	n->line = t->line;
	return n;
}

static Node* parse_postfix(void) {
	Node* n = parse_primary();
	while(is_op(cur(), OP_INC) || is_op(cur(), OP_DEC)) {
		int op = cur()->op;
		parse_i++;
		Node* p = node_new(N_POSTFIX);
		p->op = op;
		p->a = n;
		n = p;
	}
	return n;
}

static Node* parse_unary(void) {
	if(is_op(cur(), OP_NOT) || is_op(cur(), OP_SUB) || is_op(cur(), OP_ADD) ||
			is_op(cur(), OP_INC) || is_op(cur(), OP_DEC)) {
		int op = cur()->op;
		parse_i++;
		Node* n = node_new(op == OP_INC || op == OP_DEC ? N_PREINC : N_UNARY);
		n->op = op;
		n->a = parse_unary();
		return n;
	}
	return parse_postfix();
}

static Node* parse_pow(void) {
	Node* n = parse_unary();
	if(is_op(cur(), OP_POW)) {
		parse_i++;
		Node* rhs = parse_unary();
		Node* b = node_new(N_BIN);
		b->op = OP_POW;
		b->a = n;
		b->b = rhs;
		return b;
	}
	return n;
}

static Node* parse_mul(void) {
	Node* n = parse_pow();
	while(is_op(cur(), OP_MUL) || is_op(cur(), OP_DIV) || is_op(cur(), OP_MOD)) {
		int op = cur()->op;
		parse_i++;
		Node* rhs = parse_pow();
		Node* b = node_new(N_BIN);
		b->op = op;
		b->a = n;
		b->b = rhs;
		n = b;
	}
	return n;
}

static Node* parse_add(void) {
	Node* n = parse_mul();
	while(is_op(cur(), OP_ADD) || is_op(cur(), OP_SUB)) {
		int op = cur()->op;
		parse_i++;
		Node* rhs = parse_mul();
		Node* b = node_new(N_BIN);
		b->op = op;
		b->a = n;
		b->b = rhs;
		n = b;
	}
	return n;
}

static Node* parse_concat(void) {
	Node* n = parse_add();
	while(can_start_concat(cur())) {
		Node* rhs = parse_add();
		Node* b = node_new(N_BIN);
		b->op = OP_NONE; /* concat */
		b->a = n;
		b->b = rhs;
		n = b;
	}
	return n;
}

static Node* parse_match(void) {
	Node* n = parse_concat();
	while(is_op(cur(), OP_MATCH) || is_op(cur(), OP_NMATCH)) {
		int op = cur()->op;
		parse_i++;
		Node* rhs = parse_concat();
		Node* b = node_new(N_BIN);
		b->op = op;
		b->a = n;
		b->b = rhs;
		n = b;
	}
	return n;
}

static Node* parse_rel(void) {
	Node* n = parse_match();
	for(;;) {
		int op = cur()->op;
		if(cur()->type != T_OP) break;
		if(op == OP_EQ || op == OP_NE || op == OP_LT || op == OP_LE || op == OP_GE ||
				(op == OP_GT && !parse_no_gt)) {
			parse_i++;
			Node* rhs = parse_match();
			Node* b = node_new(N_BIN);
			b->op = op;
			b->a = n;
			b->b = rhs;
			n = b;
			continue;
		}
		break;
	}
	return n;
}

static Node* parse_in(void) {
	Node* n = parse_rel();
	if(is_kw(cur(), "in")) {
		parse_i++;
		if(cur()->type != T_ID) { perr("expected array name after in"); return n; }
		Node* arr = node_new(N_VAR);
		arr->str = ct_xstrdup(cur()->text);
		arr->line = cur()->line;
		parse_i++;
		Node* b = node_new(N_IN);
		b->a = n;
		b->b = arr;
		return b;
	}
	return n;
}

static Node* parse_and(void) {
	Node* n = parse_in();
	while(is_op(cur(), OP_AND)) {
		parse_i++;
		Node* rhs = parse_in();
		Node* b = node_new(N_BIN);
		b->op = OP_AND;
		b->a = n;
		b->b = rhs;
		n = b;
	}
	return n;
}

static Node* parse_or(void) {
	Node* n = parse_and();
	while(is_op(cur(), OP_OR)) {
		parse_i++;
		Node* rhs = parse_and();
		Node* b = node_new(N_BIN);
		b->op = OP_OR;
		b->a = n;
		b->b = rhs;
		n = b;
	}
	return n;
}

static Node* parse_ternary(void) {
	Node* cond = parse_or();
	if(is_op(cur(), OP_QUESTION)) {
		parse_i++;
		Node* a = parse_expr();
		expect_op(OP_COLON);
		Node* b = parse_expr();
		Node* t = node_new(N_TERNARY);
		t->a = cond; t->b = a; t->c = b;
		return t;
	}
	return cond;
}

static Node* parse_assign(void) {
	Node* left = parse_ternary();
	if(cur()->type == T_OP && (cur()->op == OP_ASSIGN || cur()->op == OP_ADDEQ ||
			cur()->op == OP_SUBEQ || cur()->op == OP_MULEQ || cur()->op == OP_DIVEQ ||
			cur()->op == OP_MODEQ || cur()->op == OP_POWEQ)) {
		int op = cur()->op;
		parse_i++;
		Node* right = parse_assign();
		Node* a = node_new(N_ASSIGN);
		a->op = op;
		a->a = left;
		a->b = right;
		return a;
	}
	return left;
}

static Node* parse_expr(void) {
	return parse_assign();
}

static Node* parse_block(void) {
	expect_op(OP_LBRACE);
	Node* b = node_new(N_BLOCK);
	int closed = 0;
	for(;;) {
		skip_seps();
		if(cur()->type == T_EOF) break;
		if(is_op(cur(), OP_RBRACE)) { parse_i++; closed = 1; break; }
		Node* s = parse_stmt();
		if(s != NULL) {
			b->list = (Node**)ct_xrealloc(b->list, (size_t)(b->nlist + 1) * sizeof(Node*));
			b->list[b->nlist++] = s;
		}
		if(parse_error) break;
	}
	if(!closed && !parse_error) perr("missing '}'");
	return b;
}

static Node* parse_print(int is_printf) {
	Node* n = node_new(is_printf ? N_PRINTF : N_PRINT);
	parse_i++; /* print / printf */
	int save = parse_no_gt;
	parse_no_gt = 1;
	if(!(cur()->type == T_SEP || cur()->type == T_EOF || is_op(cur(), OP_RBRACE) ||
			is_op(cur(), OP_SEMI))) {
		for(;;) {
			Node* e = parse_expr();
			n->list = (Node**)ct_xrealloc(n->list, (size_t)(n->nlist + 1) * sizeof(Node*));
			n->list[n->nlist++] = e;
			if(is_op(cur(), OP_COMMA)) { parse_i++; continue; }
			break;
		}
	}
	if(cur()->type == T_OP && (cur()->op == OP_GT || cur()->op == OP_GTGT)) {
		n->redir = cur()->op == OP_GT ? 1 : 2;
		parse_i++;
		parse_no_gt = 0;
		n->c = parse_expr();
	}
	parse_no_gt = save;
	return n;
}

static Node* parse_stmt(void) {
	skip_seps();
	Tok* t = cur();
	if(t->type == T_EOF) return node_new(N_NOOP);
	if(is_op(t, OP_LBRACE)) return parse_block();
	if(is_kw(t, "if")) {
		parse_i++;
		expect_op(OP_LPAREN);
		Node* cond = parse_expr();
		expect_op(OP_RPAREN);
		skip_seps();
		Node* then_s = parse_stmt();
		skip_seps();
		Node* else_s = NULL;
		if(is_kw(cur(), "else")) {
			parse_i++;
			skip_seps();
			else_s = parse_stmt();
		}
		Node* n = node_new(N_IF);
		n->a = cond; n->b = then_s; n->c = else_s;
		return n;
	}
	if(is_kw(t, "while")) {
		parse_i++;
		expect_op(OP_LPAREN);
		Node* cond = parse_expr();
		expect_op(OP_RPAREN);
		skip_seps();
		Node* body = parse_stmt();
		Node* n = node_new(N_WHILE);
		n->a = cond; n->b = body;
		return n;
	}
	if(is_kw(t, "do")) {
		parse_i++;
		skip_seps();
		Node* body = parse_stmt();
		skip_seps();
		if(!is_kw(cur(), "while")) perr("expected while after do body");
		else parse_i++;
		expect_op(OP_LPAREN);
		Node* cond = parse_expr();
		expect_op(OP_RPAREN);
		Node* n = node_new(N_DO);
		n->a = body; n->b = cond;
		return n;
	}
	if(is_kw(t, "for")) {
		parse_i++;
		expect_op(OP_LPAREN);
		/* for (var in arr) */
		if(cur()->type == T_ID && peek(1)->type == T_ID && is_kw(peek(1), "in")) {
			Node* var = node_new(N_VAR);
			var->str = ct_xstrdup(cur()->text);
			parse_i += 2;
			Node* arr = node_new(N_VAR);
			arr->str = ct_xstrdup(cur()->text);
			parse_i++;
			expect_op(OP_RPAREN);
			skip_seps();
			Node* body = parse_stmt();
			Node* n = node_new(N_FORIN);
			n->a = var; n->b = arr; n->d = body;
			return n;
		}
		Node* init = NULL;
		if(!is_op(cur(), OP_SEMI) && !is_op(cur(), OP_RPAREN) && cur()->type != T_SEP)
			init = parse_expr();
		while(cur()->type == T_SEP || is_op(cur(), OP_SEMI)) parse_i++; /* ; */
		Node* cond = NULL;
		if(!(cur()->type == T_SEP || is_op(cur(), OP_SEMI) || is_op(cur(), OP_RPAREN)))
			cond = parse_expr();
		expect_op(OP_SEMI);
		Node* incr = NULL;
		if(!is_op(cur(), OP_RPAREN)) incr = parse_expr();
		expect_op(OP_RPAREN);
		skip_seps();
		Node* body = parse_stmt();
		Node* n = node_new(N_FOR);
		n->a = init; n->b = cond; n->c = incr; n->d = body;
		return n;
	}
	if(is_kw(t, "next")) { parse_i++; return node_new(N_NEXT); }
	if(is_kw(t, "break")) { parse_i++; return node_new(N_BREAK); }
	if(is_kw(t, "continue")) { parse_i++; return node_new(N_CONTINUE); }
	if(is_kw(t, "exit")) {
		parse_i++;
		Node* n = node_new(N_EXIT);
		if(!(cur()->type == T_SEP || cur()->type == T_EOF || is_op(cur(), OP_RBRACE) || is_op(cur(), OP_SEMI)))
			n->a = parse_expr();
		return n;
	}
	if(is_kw(t, "return")) {
		parse_i++;
		Node* n = node_new(N_RETURN);
		if(!(cur()->type == T_SEP || cur()->type == T_EOF || is_op(cur(), OP_RBRACE) || is_op(cur(), OP_SEMI)))
			n->a = parse_expr();
		return n;
	}
	if(is_kw(t, "delete")) {
		parse_i++;
		if(cur()->type != T_ID) { perr("expected array name after delete"); return node_new(N_NOOP); }
		Node* arr = node_new(N_VAR);
		arr->str = ct_xstrdup(cur()->text);
		parse_i++;
		if(is_op(cur(), OP_LBRACKET)) {
			parse_i++;
			Node* idx = parse_expr();
			expect_op(OP_RBRACKET);
			Node* d = node_new(N_DELETE);
			d->a = arr; d->b = idx;
			return d;
		}
		Node* d = node_new(N_DELETE);
		d->a = arr; d->b = NULL;
		return d;
	}
	if(is_kw(t, "print")) return parse_print(0);
	if(is_kw(t, "printf")) return parse_print(1);
	{
		Node* e = parse_expr();
		Node* s = node_new(N_EXPR);
		s->a = e;
		return s;
	}
}

static void parse_function(void) {
	parse_i++; /* function / func */
	if(cur()->type != T_ID) { perr("expected function name"); return; }
	Func f;
	memset(&f, 0, sizeof(f));
	f.name = ct_xstrdup(cur()->text);
	parse_i++;
	expect_op(OP_LPAREN);
	if(!is_op(cur(), OP_RPAREN)) {
		for(;;) {
			if(cur()->type != T_ID) { perr("expected parameter"); break; }
			f.params = (char**)ct_xrealloc(f.params, (size_t)(f.nparams + 1) * sizeof(char*));
			f.params[f.nparams++] = ct_xstrdup(cur()->text);
			parse_i++;
			if(is_op(cur(), OP_COMMA)) { parse_i++; continue; }
			break;
		}
	}
	expect_op(OP_RPAREN);
	skip_seps();
	f.body = parse_block();
	funcs = (Func*)ct_xrealloc(funcs, (size_t)(nfuncs + 1) * sizeof(Func));
	funcs[nfuncs++] = f;
}

static int parse_program(void) {
	while(!parse_error && cur()->type != T_EOF) {
		skip_seps();
		if(cur()->type == T_EOF) break;
		if(is_kw(cur(), "function") || is_kw(cur(), "func")) { parse_function(); continue; }
		if(is_kw(cur(), "BEGIN")) {
			parse_i++;
			skip_seps();
			Rule r;
			memset(&r, 0, sizeof(r));
			r.kind = 1;
			r.action = parse_block();
			rules = (Rule*)ct_xrealloc(rules, (size_t)(nrules + 1) * sizeof(Rule));
			rules[nrules++] = r;
			continue;
		}
		if(is_kw(cur(), "END")) {
			parse_i++;
			skip_seps();
			Rule r;
			memset(&r, 0, sizeof(r));
			r.kind = 2;
			r.action = parse_block();
			rules = (Rule*)ct_xrealloc(rules, (size_t)(nrules + 1) * sizeof(Rule));
			rules[nrules++] = r;
			continue;
		}
		Rule r;
		memset(&r, 0, sizeof(r));
		r.kind = 0;
		if(is_op(cur(), OP_LBRACE)) {
			r.pat1 = NULL;
			r.action = parse_block();
		}
		else {
			r.pat1 = parse_expr();
			if(is_op(cur(), OP_COMMA)) {
				parse_i++;
				r.pat2 = parse_expr();
			}
			skip_seps();
			if(is_op(cur(), OP_LBRACE))
				r.action = parse_block();
			else
				r.action = NULL; /* default print $0 */
		}
		rules = (Rule*)ct_xrealloc(rules, (size_t)(nrules + 1) * sizeof(Rule));
		rules[nrules++] = r;
	}
	return parse_error ? -1 : 0;
}

/* ------------------------------------------------------------------ */
/* Runtime values, variables, arrays                                   */
/* ------------------------------------------------------------------ */
typedef struct {
	int is_num;
	double num;
	char* str;
} Value;

typedef struct ArrEntry {
	char* key;
	Value val;
	struct ArrEntry* next;
} ArrEntry;

typedef struct Arr {
	ArrEntry* head;
	int count;
} Arr;

typedef struct Var {
	char* name;
	Value val;
	Arr* arr;
	struct Var* next;
} Var;

static Var* vars = NULL;

static Value val_num(double d) {
	Value v;
	v.is_num = 1; v.num = d; v.str = NULL;
	return v;
}
static Value val_str(const char* s) {
	Value v;
	v.is_num = 0; v.num = 0; v.str = ct_xstrdup(s ? s : "");
	return v;
}
static void val_free(Value* v) {
	if(v->str) { free(v->str); v->str = NULL; }
}
static Value val_copy(const Value* v) {
	Value out = *v;
	out.str = v->str ? ct_xstrdup(v->str) : NULL;
	return out;
}

static const char* val_cstr(Value* v, const char* fmt);

static Var* var_get(const char* name) {
	Var* v;
	for(v = vars; v != NULL; v = v->next)
		if(strcmp(v->name, name) == 0) return v;
	v = (Var*)ct_xcalloc(1, sizeof(Var));
	v->name = ct_xstrdup(name);
	v->val = val_str("");
	v->next = vars;
	vars = v;
	return v;
}

static Arr* var_arr(const char* name) {
	Var* v = var_get(name);
	if(v->arr == NULL) v->arr = (Arr*)ct_xcalloc(1, sizeof(Arr));
	return v->arr;
}

static ArrEntry* arr_find(Arr* a, const char* key) {
	ArrEntry* e;
	for(e = a->head; e; e = e->next)
		if(strcmp(e->key, key) == 0) return e;
	return NULL;
}
static ArrEntry* arr_set(Arr* a, const char* key) {
	ArrEntry* e = arr_find(a, key);
	if(e) return e;
	e = (ArrEntry*)ct_xcalloc(1, sizeof(ArrEntry));
	e->key = ct_xstrdup(key);
	e->val = val_str("");
	e->next = a->head;
	a->head = e;
	a->count++;
	return e;
}
static void arr_clear(Arr* a) {
	ArrEntry* e = a->head;
	while(e) {
		ArrEntry* n = e->next;
		free(e->key); val_free(&e->val); free(e);
		e = n;
	}
	a->head = NULL; a->count = 0;
}
static void arr_delete(Arr* a, const char* key) {
	ArrEntry** pp = &a->head;
	while(*pp) {
		if(strcmp((*pp)->key, key) == 0) {
			ArrEntry* e = *pp;
			*pp = e->next;
			free(e->key); val_free(&e->val); free(e);
			a->count--;
			return;
		}
		pp = &(*pp)->next;
	}
}

static void set_var_str(const char* name, const char* s) {
	Var* v = var_get(name);
	val_free(&v->val);
	v->val = val_str(s);
}
static void set_var_num(const char* name, double d) {
	Var* v = var_get(name);
	val_free(&v->val);
	v->val = val_num(d);
}
static const char* get_var_str(const char* name) {
	Var* v = var_get(name);
	return val_cstr(&v->val, "%.6g");
}
static double get_var_num(const char* name) {
	Var* v = var_get(name);
	if(v->val.is_num) return v->val.num;
	return strtod(v->val.str ? v->val.str : "0", NULL);
}

/* fields */
static char* record = NULL;
static char** fields = NULL; /* 1..NF; fields[0] unused */
static int nfields = 0;
static int max_fields = 0;

static void fields_clear(void) {
	int i;
	for(i = 1; i <= nfields; i++) { free(fields[i]); fields[i] = NULL; }
	nfields = 0;
	set_var_num("NF", 0);
}
static void fields_set(int idx, const char* s) {
	if(idx <= 0) return;
	if(idx >= max_fields) {
		int oldmax = max_fields;
		int newmax = max_fields == 0 ? 16 : max_fields * 2;
		while(newmax <= idx) newmax *= 2;
		fields = (char**)ct_xrealloc(fields, (size_t)newmax * sizeof(char*));
		while(max_fields < newmax) fields[max_fields++] = NULL;
		(void)oldmax;
	}
	free(fields[idx]);
	fields[idx] = ct_xstrdup(s ? s : "");
	if(idx > nfields) {
		int i;
		for(i = nfields + 1; i < idx; i++) {
			free(fields[i]);
			fields[i] = ct_xstrdup("");
		}
		nfields = idx;
		set_var_num("NF", nfields);
	}
}
static void rebuild_record(void) {
	CtBuf b;
	ct_buf_init(&b);
	const char* ofs = get_var_str("OFS");
	int i;
	for(i = 1; i <= nfields; i++) {
		if(i > 1) ct_buf_add(&b, ofs);
		ct_buf_add(&b, fields[i] ? fields[i] : "");
	}
	free(record);
	record = ct_xstrdup(b.data);
	ct_buf_free(&b);
}

static int looks_numeric(const char* s) {
	if(s == NULL) return 0;
	while(isspace((unsigned char)*s)) s++;
	if(*s == 0) return 0;
	char* endp;
	(void)strtod(s, &endp);
	while(isspace((unsigned char)*endp)) endp++;
	return endp > s && *endp == 0;
}

static void split_record(void) {
	fields_clear();
	if(record == NULL) { record = ct_xstrdup(""); }
	const char* fs = get_var_str("FS");
	int idx = 0;
	if(strcmp(fs, " ") == 0) {
		const char* p = record;
		while(*p) {
			while(*p && isspace((unsigned char)*p)) p++;
			if(!*p) break;
			const char* s = p;
			while(*p && !isspace((unsigned char)*p)) p++;
			char* f = ct_xstrndup(s, (size_t)(p - s));
			fields_set(++idx, f);
			free(f);
		}
	}
	else if(fs[0] != 0 && fs[1] == 0) {
		char d = fs[0];
		const char* p = record;
		const char* s = p;
		for(;;) {
			if(*p == d || *p == 0) {
				char* f = ct_xstrndup(s, (size_t)(p - s));
				fields_set(++idx, f);
				free(f);
				if(*p == 0) break;
				s = p + 1;
			}
			p++;
		}
	}
	else {
		/* regex FS */
		regex_t re;
		if(regcomp(&re, fs, REG_EXTENDED) == 0) {
			const char* p = record;
			while(1) {
				regmatch_t pm[1];
				if(regexec(&re, p, 1, pm, 0) != 0) {
					fields_set(++idx, p);
					break;
				}
				char* f = ct_xstrndup(p, (size_t)pm[0].rm_so);
				fields_set(++idx, f);
				free(f);
				if(pm[0].rm_eo == 0) {
					if(*p == 0) break;
					p++;
				}
				else p += pm[0].rm_eo;
				if(*p == 0) { fields_set(++idx, ""); break; }
			}
			regfree(&re);
		}
		else fields_set(++idx, record);
	}
}

static void set_record(const char* s) {
	free(record);
	record = ct_xstrdup(s ? s : "");
	split_record();
}

/* format value to string */
static char* value_to_str(Value* v, const char* fmt) {
	if(v->is_num) {
		char buf[64];
		snprintf(buf, sizeof(buf), fmt ? fmt : "%.6g", v->num);
		free(v->str);
		v->str = ct_xstrdup(buf);
	}
	if(v->str == NULL) v->str = ct_xstrdup("");
	return v->str;
}
static const char* val_cstr(Value* v, const char* fmt) {
	return value_to_str(v, fmt);
}
static double value_to_num(Value* v) {
	if(v->is_num) return v->num;
	if(v->str == NULL) return 0;
	char* endp;
	double d = strtod(v->str, &endp);
	if(endp == v->str) return 0;
	return d;
}
static int value_truth(Value* v) {
	if(v->is_num) return v->num != 0;
	if(v->str && looks_numeric(v->str)) return strtod(v->str, NULL) != 0;
	return v->str != NULL && v->str[0] != 0;
}
static int value_compare(Value* a, Value* b) {
	int an = a->is_num || looks_numeric(a->str);
	int bn = b->is_num || looks_numeric(b->str);
	if(an && bn) {
		double da = value_to_num(a);
		double db = value_to_num(b);
		return da < db ? -1 : (da > db ? 1 : 0);
	}
	const char* sa = val_cstr(a, "%.6g");
	const char* sb = val_cstr(b, "%.6g");
	int c = strcmp(sa, sb);
	return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

/* regex helpers */
static int regex_match_str(const char* pattern, const char* s, regmatch_t* pm, int nsub) {
	regex_t re;
	if(regcomp(&re, pattern, REG_EXTENDED) != 0) return 0;
	int rc = regexec(&re, s, (size_t)nsub, pm, 0);
	regfree(&re);
	return rc == 0;
}

/* AST evaluation */
enum Flow { FLOW_NORMAL = 0, FLOW_BREAK, FLOW_CONTINUE, FLOW_NEXT, FLOW_EXIT, FLOW_RETURN };
static enum Flow flow = FLOW_NORMAL;
static Value return_val;
static int exit_code_val = 0;

static Value eval_expr(Node* n);
static Value eval_call(Node* n);
static int assign_lvalue(Node* lv, Value v);
static void eval_stmt(Node* n);

static int array_key_from_node(Node* idx, char** out_key) {
	Value v = eval_expr(idx);
	char* s = ct_xstrdup(val_cstr(&v, "%.6g"));
	val_free(&v);
	*out_key = s;
	return 0;
}

static Value get_field_value(int idx) {
	if(idx == 0) return val_str(record ? record : "");
	if(idx >= 1 && idx <= nfields) return val_str(fields[idx] ? fields[idx] : "");
	return val_str("");
}

static Value eval_expr(Node* n) {
	if(n == NULL) return val_num(0);
	switch(n->kind) {
		case N_NUM: return val_num(n->num);
		case N_STR: return val_str(n->str);
		case N_REGEX: {
			/* regex literal evaluates against $0 */
			regmatch_t pm[1];
			int m = regex_match_str(n->str, record ? record : "", pm, 1);
			return val_num(m ? 1 : 0);
		}
		case N_VAR: {
			Var* v = var_get(n->str);
			return val_copy(&v->val);
		}
		case N_FIELD: {
			Value idxv = eval_expr(n->a);
			int idx = (int)value_to_num(&idxv);
			val_free(&idxv);
			return get_field_value(idx);
		}
		case N_INDEX: {
			char* key = NULL;
			array_key_from_node(n->a, &key);
			if(n->b) {
				char* key2 = NULL;
				array_key_from_node(n->b, &key2);
				const char* subsep = get_var_str("SUBSEP");
				CtBuf b; ct_buf_init(&b);
				ct_buf_add(&b, key); ct_buf_add(&b, subsep); ct_buf_add(&b, key2);
				free(key); free(key2); key = b.data;
			}
			Arr* a = var_arr(n->str);
			ArrEntry* e = arr_find(a, key);
			Value out = e ? val_copy(&e->val) : val_str("");
			free(key);
			return out;
		}
		case N_ASSIGN: {
			Value rhs;
			if(n->op == OP_ASSIGN) rhs = eval_expr(n->b);
			else {
				Value lv = eval_expr(n->a);
				Value rv = eval_expr(n->b);
				double a = value_to_num(&lv);
				double b = value_to_num(&rv);
				double r = 0;
				if(n->op == OP_ADDEQ) r = a + b;
				else if(n->op == OP_SUBEQ) r = a - b;
				else if(n->op == OP_MULEQ) r = a * b;
				else if(n->op == OP_DIVEQ) r = b == 0 ? 0 : a / b;
				else if(n->op == OP_MODEQ) r = b == 0 ? 0 : fmod(a, b);
				else if(n->op == OP_POWEQ) r = pow(a, b);
				rhs = val_num(r);
				val_free(&lv); val_free(&rv);
			}
			Value c = val_copy(&rhs);
			assign_lvalue(n->a, rhs);
			return c;
		}
		case N_PREINC:
		case N_POSTFIX: {
			int is_pre = n->kind == N_PREINC;
			Value old = eval_expr(n->a);
			double d = value_to_num(&old);
			double nd = n->op == OP_INC ? d + 1 : d - 1;
			Value nv = val_num(nd);
			assign_lvalue(n->a, nv);
			if(is_pre) { val_free(&old); return nv; }
			val_free(&nv);
			return old;
		}
		case N_UNARY: {
			Value a = eval_expr(n->a);
			if(n->op == OP_NOT) {
				int t = !value_truth(&a);
				val_free(&a);
				return val_num(t);
			}
			double d = value_to_num(&a);
			val_free(&a);
			if(n->op == OP_SUB) return val_num(-d);
			return val_num(d);
		}
		case N_BIN: {
			if(n->op == OP_AND) {
				Value a = eval_expr(n->a);
				if(!value_truth(&a)) { val_free(&a); return val_num(0); }
				val_free(&a);
				Value b = eval_expr(n->b);
				int t = value_truth(&b);
				val_free(&b);
				return val_num(t ? 1 : 0);
			}
			if(n->op == OP_OR) {
				Value a = eval_expr(n->a);
				if(value_truth(&a)) { val_free(&a); return val_num(1); }
				val_free(&a);
				Value b = eval_expr(n->b);
				int t = value_truth(&b);
				val_free(&b);
				return val_num(t ? 1 : 0);
			}
			if(n->op == OP_MATCH || n->op == OP_NMATCH) {
				Value a = eval_expr(n->a);
				const char* s = val_cstr(&a, "%.6g");
				char* pat;
				if(n->b->kind == N_REGEX) pat = ct_xstrdup(n->b->str);
				else { Value b = eval_expr(n->b); pat = ct_xstrdup(val_cstr(&b, "%.6g")); val_free(&b); }
				regmatch_t pm[1];
				int m = regex_match_str(pat, s, pm, 1);
				free(pat);
				val_free(&a);
				if(n->op == OP_NMATCH) m = !m;
				return val_num(m ? 1 : 0);
			}
			Value a = eval_expr(n->a);
			Value b = eval_expr(n->b);
			Value out;
			if(n->op == OP_NONE) { /* concatenation */
				const char* sa = val_cstr(&a, "%.6g");
				const char* sb = val_cstr(&b, "%.6g");
				CtBuf buf; ct_buf_init(&buf);
				ct_buf_add(&buf, sa); ct_buf_add(&buf, sb);
				out = val_str(buf.data);
				ct_buf_free(&buf);
			}
			else if(n->op == OP_EQ || n->op == OP_NE || n->op == OP_LT ||
					n->op == OP_LE || n->op == OP_GT || n->op == OP_GE) {
				int c = value_compare(&a, &b);
				int r = 0;
				if(n->op == OP_EQ) r = c == 0;
				else if(n->op == OP_NE) r = c != 0;
				else if(n->op == OP_LT) r = c < 0;
				else if(n->op == OP_LE) r = c <= 0;
				else if(n->op == OP_GT) r = c > 0;
				else r = c >= 0;
				out = val_num(r);
			}
			else {
				double da = value_to_num(&a);
				double db = value_to_num(&b);
				double r = 0;
				if(n->op == OP_ADD) r = da + db;
				else if(n->op == OP_SUB) r = da - db;
				else if(n->op == OP_MUL) r = da * db;
				else if(n->op == OP_DIV) r = db == 0 ? 0 : da / db;
				else if(n->op == OP_MOD) r = db == 0 ? 0 : fmod(da, db);
				else if(n->op == OP_POW) r = pow(da, db);
				out = val_num(r);
			}
			val_free(&a); val_free(&b);
			return out;
		}
		case N_TERNARY: {
			Value c = eval_expr(n->a);
			int t = value_truth(&c);
			val_free(&c);
			return eval_expr(t ? n->b : n->c);
		}
		case N_IN: {
			char* key = NULL;
			array_key_from_node(n->a, &key);
			Arr* a = (n->b->kind == N_VAR) ? var_arr(n->b->str) : NULL;
			int found = a && arr_find(a, key) != NULL;
			free(key);
			return val_num(found ? 1 : 0);
		}
		case N_CALL: {
			return eval_call(n);
		}
	}
	return val_num(0);
}

/* forward for formatted output */
static char* awk_format(const char* fmt, Value* args, int nargs, int* next_arg);

static int assign_lvalue(Node* lv, Value v) {
	if(lv->kind == N_VAR) {
		if(strcmp(lv->str, "NF") == 0) {
			int nnf = (int)value_to_num(&v);
			if(nnf < 0) nnf = 0;
			int i;
			if(nnf < nfields) {
				for(i = nnf + 1; i <= nfields; i++) { free(fields[i]); fields[i] = NULL; }
				nfields = nnf;
			}
			else if(nnf > nfields) {
				for(i = nfields + 1; i <= nnf; i++) fields_set(i, "");
				nfields = nnf;
			}
			set_var_num("NF", nfields);
			rebuild_record();
			return 0;
		}
		Var* var = var_get(lv->str);
		val_free(&var->val);
		var->val = val_copy(&v);
		return 0;
	}
	if(lv->kind == N_FIELD) {
		Value idxv = eval_expr(lv->a);
		int idx = (int)value_to_num(&idxv);
		val_free(&idxv);
		const char* s = val_cstr(&v, "%.6g");
		if(idx == 0) set_record(s);
		else {
			fields_set(idx, s);
			rebuild_record();
		}
		return 0;
	}
	if(lv->kind == N_INDEX) {
		char* key = NULL;
		Arr* a = var_arr(lv->str);
		array_key_from_node(lv->a, &key);
		if(lv->b) {
			char* key2 = NULL;
			array_key_from_node(lv->b, &key2);
			const char* subsep = get_var_str("SUBSEP");
			CtBuf b; ct_buf_init(&b);
			ct_buf_add(&b, key); ct_buf_add(&b, subsep); ct_buf_add(&b, key2);
			free(key); free(key2); key = b.data;
		}
		ArrEntry* e = arr_set(a, key);
		val_free(&e->val);
		e->val = val_copy(&v);
		free(key);
		return 0;
	}
	return -1;
}

static int find_func(const char* name) {
	int i;
	for(i = 0; i < nfuncs; i++)
		if(strcmp(funcs[i].name, name) == 0) return i;
	return -1;
}

static void exec_stmt_node(Node* n);

static Value eval_call(Node* n) {
	const char* name = n->str;
	int nargs = n->nlist;
	if(strcmp(name, "length") == 0) {
		if(nargs == 0) return val_num((double)strlen(record ? record : ""));
		if(n->list[0]->kind == N_VAR) {
			Var* v = var_get(n->list[0]->str);
			if(v->arr) return val_num(v->arr->count);
		}
		Value a = eval_expr(n->list[0]);
		const char* s = val_cstr(&a, "%.6g");
		double len = (double)strlen(s);
		val_free(&a);
		return val_num(len);
	}
	if(strcmp(name, "substr") == 0) {
		Value sv = eval_expr(n->list[0]);
		Value mv = eval_expr(n->list[1]);
		const char* s = val_cstr(&sv, "%.6g");
		int start = (int)value_to_num(&mv);
		int len = (int)strlen(s);
		if(nargs >= 3) {
			Value lv = eval_expr(n->list[2]);
			len = (int)value_to_num(&lv);
			val_free(&lv);
		}
		else len = (int)strlen(s) - (start - 1);
		if(start < 1) { len += start - 1; start = 1; }
		if(len < 0) len = 0;
		if(start > (int)strlen(s)) { start = (int)strlen(s) + 1; len = 0; }
		if(start - 1 + len > (int)strlen(s)) len = (int)strlen(s) - (start - 1);
		char* out = ct_xstrndup(s + start - 1, (size_t)len);
		Value v = val_str(out);
		free(out);
		val_free(&sv); val_free(&mv);
		return v;
	}
	if(strcmp(name, "index") == 0) {
		Value a = eval_expr(n->list[0]);
		Value b = eval_expr(n->list[1]);
		const char* sa = val_cstr(&a, "%.6g");
		const char* sb = val_cstr(&b, "%.6g");
		const char* p = strstr(sa, sb);
		double r = p ? (double)(p - sa) + 1 : 0;
		val_free(&a); val_free(&b);
		return val_num(r);
	}
	if(strcmp(name, "tolower") == 0 || strcmp(name, "toupper") == 0) {
		Value a = eval_expr(n->list[0]);
		char* s = ct_xstrdup(val_cstr(&a, "%.6g"));
		char* p = s;
		while(*p) { *p = (char)(name[2] == 'l' ? tolower((unsigned char)*p) : toupper((unsigned char)*p)); p++; }
		Value v = val_str(s); free(s); val_free(&a);
		return v;
	}
	if(strcmp(name, "int") == 0) {
		Value a = eval_expr(n->list[0]);
		double d = (double)(long long)value_to_num(&a);
		val_free(&a);
		return val_num(d);
	}
	if(strcmp(name, "sqrt") == 0 || strcmp(name, "exp") == 0 || strcmp(name, "log") == 0 ||
			strcmp(name, "sin") == 0 || strcmp(name, "cos") == 0) {
		Value a = eval_expr(n->list[0]);
		double d = value_to_num(&a);
		val_free(&a);
		double r = 0;
		if(strcmp(name, "sqrt") == 0) r = sqrt(d);
		else if(strcmp(name, "exp") == 0) r = exp(d);
		else if(strcmp(name, "log") == 0) r = log(d);
		else if(strcmp(name, "sin") == 0) r = sin(d);
		else r = cos(d);
		return val_num(r);
	}
	if(strcmp(name, "atan2") == 0) {
		Value a = eval_expr(n->list[0]); Value b = eval_expr(n->list[1]);
		double r = atan2(value_to_num(&a), value_to_num(&b));
		val_free(&a); val_free(&b);
		return val_num(r);
	}
	if(strcmp(name, "rand") == 0) return val_num((double)rand() / (double)RAND_MAX);
	if(strcmp(name, "srand") == 0) {
		unsigned seed = 0;
		if(nargs > 0) { Value a = eval_expr(n->list[0]); seed = (unsigned)value_to_num(&a); val_free(&a); }
		srand(seed);
		return val_num((double)seed);
	}
	if(strcmp(name, "sprintf") == 0) {
		Value* args = (Value*)ct_xcalloc((size_t)(nargs > 0 ? nargs - 1 : 1), sizeof(Value));
		int i;
		for(i = 1; i < nargs; i++) args[i - 1] = eval_expr(n->list[i]);
		Value fmtv = eval_expr(n->list[0]);
		const char* fmt = val_cstr(&fmtv, "%.6g");
		int na = 0;
		char* res = awk_format(fmt, args, nargs - 1, &na);
		Value v = val_str(res);
		free(res);
		val_free(&fmtv);
		for(i = 0; i < nargs - 1; i++) val_free(&args[i]);
		free(args);
		return v;
	}
	if(strcmp(name, "split") == 0) {
		if(nargs < 2) return val_num(0);
		Value sv = eval_expr(n->list[0]);
		const char* s = ct_xstrdup(val_cstr(&sv, "%.6g"));
		if(n->list[1]->kind != N_VAR) { free((void*)s); val_free(&sv); return val_num(0); }
		const char* arrname = n->list[1]->str;
		Arr* a = var_arr(arrname);
		arr_clear(a);
		Value fv = val_num(0);
		const char* sep = get_var_str("FS");
		if(nargs >= 3) { fv = eval_expr(n->list[2]); sep = val_cstr(&fv, "%.6g"); }
		/* split s by sep */
		int idx = 0;
		if(strcmp(sep, " ") == 0) {
			const char* p = s;
			while(*p) {
				while(*p && isspace((unsigned char)*p)) p++;
				if(!*p) break;
				const char* st = p;
				while(*p && !isspace((unsigned char)*p)) p++;
				char key[32]; snprintf(key, sizeof(key), "%d", ++idx);
				char* part = ct_xstrndup(st, (size_t)(p - st));
				ArrEntry* e = arr_set(a, key);
				val_free(&e->val);
				e->val = val_str(part);
				free(part);
			}
		}
		else if(sep[0] && sep[1] == 0) {
			char d = sep[0];
			const char* st = s;
			const char* p = s;
			for(;;) {
				if(*p == d || *p == 0) {
					char key[32]; snprintf(key, sizeof(key), "%d", ++idx);
					char* part = ct_xstrndup(st, (size_t)(p - st));
					ArrEntry* e = arr_set(a, key);
					val_free(&e->val);
					e->val = val_str(part);
					free(part);
					if(*p == 0) break;
					st = p + 1;
				}
				p++;
			}
		}
		else {
			char key[32]; snprintf(key, sizeof(key), "%d", ++idx);
			ArrEntry* e = arr_set(a, key);
			val_free(&e->val);
			e->val = val_str(s);
		}
		if(nargs >= 3) val_free(&fv);
		free((void*)s);
		val_free(&sv);
		return val_num(idx);
	}
	if(strcmp(name, "match") == 0) {
		Value sv = eval_expr(n->list[0]);
		const char* s = val_cstr(&sv, "%.6g");
		char* pat;
		if(n->list[1]->kind == N_REGEX) pat = ct_xstrdup(n->list[1]->str);
		else { Value pv = eval_expr(n->list[1]); pat = ct_xstrdup(val_cstr(&pv, "%.6g")); val_free(&pv); }
		regmatch_t pm[1];
		int m = regex_match_str(pat, s, pm, 1);
		free(pat);
		if(m) {
			set_var_num("RSTART", (double)pm[0].rm_so + 1);
			set_var_num("RLENGTH", (double)(pm[0].rm_eo - pm[0].rm_so));
			val_free(&sv);
			return val_num((double)pm[0].rm_so + 1);
		}
		set_var_num("RSTART", 0);
		set_var_num("RLENGTH", -1);
		val_free(&sv);
		return val_num(0);
	}
	if(strcmp(name, "sub") == 0 || strcmp(name, "gsub") == 0) {
		int global = strcmp(name, "gsub") == 0;
		char* pat;
		if(n->list[0]->kind == N_REGEX) pat = ct_xstrdup(n->list[0]->str);
		else { Value pv = eval_expr(n->list[0]); pat = ct_xstrdup(val_cstr(&pv, "%.6g")); val_free(&pv); }
		Value rv = eval_expr(n->list[1]);
		const char* repl = ct_xstrdup(val_cstr(&rv, "%.6g"));
		Node* target = nargs >= 3 ? n->list[2] : NULL;
		Value tv;
		if(target != NULL) tv = eval_expr(target);
		else tv = val_str(record ? record : "");
		const char* s = ct_xstrdup(val_cstr(&tv, "%.6g"));
		CtBuf out; ct_buf_init(&out);
		const char* p = s;
		int count = 0;
		regex_t re;
		if(regcomp(&re, pat, REG_EXTENDED) == 0) {
			for(;;) {
				regmatch_t pm[1];
				if(regexec(&re, p, 1, pm, 0) != 0) {
					ct_buf_add(&out, p);
					break;
				}
				ct_buf_addn(&out, p, (size_t)pm[0].rm_so);
				/* replacement */
				const char* r = repl;
				while(*r) {
					if(*r == '&') ct_buf_addn(&out, p + pm[0].rm_so, (size_t)(pm[0].rm_eo - pm[0].rm_so));
					else if(*r == '\\' && r[1] == '&') ct_buf_addc(&out, '&');
					else if(*r == '\\' && r[1] == '\\') ct_buf_addc(&out, '\\');
					else if(*r == '\\' && r[1]) ct_buf_addc(&out, *++r);
					else ct_buf_addc(&out, *r);
					r++;
				}
				count++;
				size_t adv = (size_t)pm[0].rm_eo;
				if(adv == 0) {
					if(p[0]) { ct_buf_addc(&out, p[0]); p++; adv = 1; }
					else break;
				}
				p += adv;
				if(!global) { ct_buf_add(&out, p); break; }
				if(*p == 0) break;
			}
			regfree(&re);
		}
		else ct_buf_add(&out, s);
		if(count > 0) {
			Value nv = val_str(out.data);
			if(target != NULL) assign_lvalue(target, nv);
			else set_record(out.data);
			val_free(&nv);
		}
		ct_buf_free(&out);
		free((void*)s); free((void*)repl); free(pat);
		val_free(&rv); val_free(&tv);
		return val_num(count);
	}
	int fi = find_func(name);
	if(fi >= 0) {
		Func* f = &funcs[fi];
		Value* oldvals = (Value*)ct_xcalloc((size_t)(f->nparams + 1), sizeof(Value));
		char** oldnames = (char**)ct_xcalloc((size_t)(f->nparams + 1), sizeof(char*));
		int i;
		/* Evaluate arguments before saving/assigning params */
		Value* argv = (Value*)ct_xcalloc((size_t)(nargs > 0 ? nargs : 1), sizeof(Value));
		for(i = 0; i < nargs; i++) argv[i] = eval_expr(n->list[i]);
		for(i = 0; i < f->nparams; i++) {
			Var* pv = var_get(f->params[i]);
			oldvals[i] = val_copy(&pv->val);
			oldnames[i] = NULL;
			val_free(&pv->val);
			pv->val = i < nargs ? val_copy(&argv[i]) : val_str("");
		}
		flow = FLOW_NORMAL;
		val_free(&return_val);
		return_val = val_num(0);
		eval_stmt(f->body);
		Value ret = val_copy(&return_val);
		for(i = 0; i < nargs; i++) val_free(&argv[i]);
		free(argv);
		for(i = 0; i < f->nparams; i++) {
			Var* pv = var_get(f->params[i]);
			val_free(&pv->val);
			pv->val = oldvals[i];
		}
		free(oldvals); free(oldnames);
		flow = FLOW_NORMAL;
		return ret;
	}
	/* unknown function */
	Value* argv = (Value*)ct_xcalloc((size_t)(nargs > 0 ? nargs : 1), sizeof(Value));
	int i;
	for(i = 0; i < nargs; i++) argv[i] = eval_expr(n->list[i]);
	fprintf(stderr, "%s: calling undefined function %s\n", prog, name);
	for(i = 0; i < nargs; i++) val_free(&argv[i]);
	free(argv);
	return val_num(0);
}

/* forward declarations for formatting/stmt */
static void append_fmt_s(CtBuf* out, const char* spec, const char* v) {
	char tmp[512];
	int n = snprintf(tmp, sizeof(tmp), spec, v);
	if(n < 0) return;
	if((size_t)n < sizeof(tmp)) ct_buf_addn(out, tmp, (size_t)n);
	else { char* big = (char*)ct_xmalloc((size_t)n + 1); snprintf(big, (size_t)n + 1, spec, v); ct_buf_addn(out, big, (size_t)n); free(big); }
}
static void append_fmt_ll(CtBuf* out, const char* spec, long long v) {
	char tmp[512];
	int n = snprintf(tmp, sizeof(tmp), spec, v);
	if(n < 0) return;
	if((size_t)n < sizeof(tmp)) ct_buf_addn(out, tmp, (size_t)n);
	else { char* big = (char*)ct_xmalloc((size_t)n + 1); snprintf(big, (size_t)n + 1, spec, v); ct_buf_addn(out, big, (size_t)n); free(big); }
}
static void append_fmt_ull(CtBuf* out, const char* spec, unsigned long long v) {
	char tmp[512];
	int n = snprintf(tmp, sizeof(tmp), spec, v);
	if(n < 0) return;
	if((size_t)n < sizeof(tmp)) ct_buf_addn(out, tmp, (size_t)n);
	else { char* big = (char*)ct_xmalloc((size_t)n + 1); snprintf(big, (size_t)n + 1, spec, v); ct_buf_addn(out, big, (size_t)n); free(big); }
}
static void append_fmt_d(CtBuf* out, const char* spec, double v) {
	char tmp[512];
	int n = snprintf(tmp, sizeof(tmp), spec, v);
	if(n < 0) return;
	if((size_t)n < sizeof(tmp)) ct_buf_addn(out, tmp, (size_t)n);
	else { char* big = (char*)ct_xmalloc((size_t)n + 1); snprintf(big, (size_t)n + 1, spec, v); ct_buf_addn(out, big, (size_t)n); free(big); }
}
static void append_fmt_c(CtBuf* out, const char* spec, char v) {
	char tmp[512];
	int n = snprintf(tmp, sizeof(tmp), spec, v);
	if(n > 0) ct_buf_addn(out, tmp, (size_t)n);
}

static char* awk_format(const char* fmt, Value* args, int nargs, int* next_arg) {
	CtBuf out;
	ct_buf_init(&out);
	const char* p = fmt;
	while(*p) {
		if(*p != '%') { ct_buf_addc(&out, *p++); continue; }
		p++;
		if(*p == '%') { ct_buf_addc(&out, '%'); p++; continue; }
		char spec[64];
		size_t sl = 0;
		spec[sl++] = '%';
		while(*p && strchr("-+ #0", *p)) spec[sl++] = *p++;
		if(*p == '*') {
			p++;
			int w = (*next_arg < nargs) ? (int)value_to_num(&args[(*next_arg)++]) : 0;
			sl += (size_t)snprintf(spec + sl, sizeof(spec) - sl, "%d", w);
		}
		else while(isdigit((unsigned char)*p)) spec[sl++] = *p++;
		if(*p == '.') {
			spec[sl++] = *p++;
			if(*p == '*') {
				p++;
				int pr = (*next_arg < nargs) ? (int)value_to_num(&args[(*next_arg)++]) : 0;
				sl += (size_t)snprintf(spec + sl, sizeof(spec) - sl, "%d", pr);
			}
			else while(isdigit((unsigned char)*p)) spec[sl++] = *p++;
		}
		char conv = *p ? *p++ : 0;
		if(conv == 0) break;
		Value* a = (*next_arg < nargs) ? &args[(*next_arg)++] : NULL;
		if(conv == 's') {
			const char* s = a ? val_cstr(a, "%.6g") : "";
			spec[sl++] = 's'; spec[sl] = 0;
			append_fmt_s(&out, spec, s);
		}
		else if(conv == 'd' || conv == 'i') {
			long long v = a ? (long long)value_to_num(a) : 0;
			spec[sl++] = 'l'; spec[sl++] = 'l'; spec[sl++] = 'd'; spec[sl] = 0;
			append_fmt_ll(&out, spec, v);
		}
		else if(conv == 'u' || conv == 'o' || conv == 'x' || conv == 'X') {
			unsigned long long v = a ? (unsigned long long)value_to_num(a) : 0;
			spec[sl++] = 'l'; spec[sl++] = 'l'; spec[sl++] = conv; spec[sl] = 0;
			append_fmt_ull(&out, spec, v);
		}
		else if(conv == 'f' || conv == 'e' || conv == 'E' || conv == 'g' || conv == 'G') {
			double v = a ? value_to_num(a) : 0;
			spec[sl++] = conv; spec[sl] = 0;
			append_fmt_d(&out, spec, v);
		}
		else if(conv == 'c') {
			char c = 0;
			if(a) {
				if(a->is_num) c = (char)(int)value_to_num(a);
				else { const char* s = val_cstr(a, "%.6g"); c = s[0]; }
			}
			spec[sl++] = 'c'; spec[sl] = 0;
			append_fmt_c(&out, spec, c);
		}
		else {
			ct_buf_addc(&out, '%'); ct_buf_addc(&out, conv);
		}
	}
	return out.data;
}

static void awk_print_redir(const char* s, Node* redir_expr, int redir, int add_nl) {
	FILE* fp = stdout;
	if(redir && redir_expr != NULL) {
		Value fv = eval_expr(redir_expr);
		const char* fn = val_cstr(&fv, "%.6g");
		fp = fopen(fn, redir == 1 ? "w" : "a");
		val_free(&fv);
		if(fp == NULL) {
			fprintf(stderr, "%s: can't redirect to file\n", prog);
			return;
		}
	}
	fputs(s, fp);
	if(add_nl) fputc('\n', fp);
	if(fp != stdout) fclose(fp);
}

static void exec_print(Node* n) {
	if(n->kind == N_PRINTF) {
		if(n->nlist == 0) return;
		Value fmtv = eval_expr(n->list[0]);
		const char* fmt = ct_xstrdup(val_cstr(&fmtv, "%.6g"));
		int nargs = n->nlist - 1;
		Value* args = (Value*)ct_xcalloc((size_t)(nargs > 0 ? nargs : 1), sizeof(Value));
		int i;
		for(i = 0; i < nargs; i++) args[i] = eval_expr(n->list[i + 1]);
		int na = 0;
		char* s = awk_format(fmt, args, nargs, &na);
		awk_print_redir(s, n->c, n->redir, 0);
		free(s);
		for(i = 0; i < nargs; i++) val_free(&args[i]);
		free(args);
		free((void*)fmt);
		val_free(&fmtv);
		return;
	}
	CtBuf out;
	ct_buf_init(&out);
	const char* ofs = ct_xstrdup(get_var_str("OFS"));
	if(n->nlist == 0) {
		ct_buf_add(&out, record ? record : "");
	}
	else {
		int i;
		for(i = 0; i < n->nlist; i++) {
			if(i > 0) ct_buf_add(&out, ofs);
			Value v = eval_expr(n->list[i]);
			/* print numbers with OFMT */
			const char* s = value_to_str(&v, get_var_str("OFMT"));
			ct_buf_add(&out, s);
			val_free(&v);
		}
	}
	ct_buf_add(&out, get_var_str("ORS"));
	awk_print_redir(out.data, n->c, n->redir, 0);
	ct_buf_free(&out);
	free((void*)ofs);
}

static void exec_stmt_node(Node* n) {
	if(n == NULL || flow != FLOW_NORMAL) return;
	switch(n->kind) {
		case N_BLOCK: {
			int i;
			for(i = 0; i < n->nlist && flow == FLOW_NORMAL; i++)
				exec_stmt_node(n->list[i]);
			break;
		}
		case N_EXPR: {
			Value v = eval_expr(n->a);
			val_free(&v);
			break;
		}
		case N_PRINT:
		case N_PRINTF:
			exec_print(n);
			break;
		case N_IF: {
			Value c = eval_expr(n->a);
			int t = value_truth(&c);
			val_free(&c);
			if(t) exec_stmt_node(n->b);
			else if(n->c) exec_stmt_node(n->c);
			break;
		}
		case N_WHILE: {
			for(;;) {
				Value c = eval_expr(n->a);
				int t = value_truth(&c);
				val_free(&c);
				if(!t) break;
				exec_stmt_node(n->b);
				if(flow == FLOW_BREAK) { flow = FLOW_NORMAL; break; }
				if(flow == FLOW_CONTINUE) { flow = FLOW_NORMAL; continue; }
				if(flow != FLOW_NORMAL) break;
			}
			break;
		}
		case N_DO: {
			for(;;) {
				exec_stmt_node(n->a);
				if(flow == FLOW_BREAK) { flow = FLOW_NORMAL; break; }
				if(flow == FLOW_CONTINUE) flow = FLOW_NORMAL;
				if(flow != FLOW_NORMAL) break;
				Value c = eval_expr(n->b);
				int t = value_truth(&c);
				val_free(&c);
				if(!t) break;
			}
			break;
		}
		case N_FOR: {
			if(n->a) { Value v = eval_expr(n->a); val_free(&v); }
			for(;;) {
				if(n->b) {
					Value c = eval_expr(n->b);
					int t = value_truth(&c);
					val_free(&c);
					if(!t) break;
				}
				exec_stmt_node(n->d);
				if(flow == FLOW_BREAK) { flow = FLOW_NORMAL; break; }
				if(flow == FLOW_CONTINUE) flow = FLOW_NORMAL;
				if(flow != FLOW_NORMAL) break;
				if(n->c) { Value v = eval_expr(n->c); val_free(&v); }
			}
			break;
		}
		case N_FORIN: {
			Arr* a = var_arr(n->b->str);
			ArrEntry* e;
			for(e = a->head; e != NULL && flow == FLOW_NORMAL; e = e->next) {
				Var* v = var_get(n->a->str);
				val_free(&v->val);
				v->val = val_str(e->key);
				exec_stmt_node(n->d);
				if(flow == FLOW_BREAK) { flow = FLOW_NORMAL; break; }
				if(flow == FLOW_CONTINUE) flow = FLOW_NORMAL;
			}
			break;
		}
		case N_NEXT: flow = FLOW_NEXT; break;
		case N_BREAK: flow = FLOW_BREAK; break;
		case N_CONTINUE: flow = FLOW_CONTINUE; break;
		case N_EXIT: {
			if(n->a) { Value v = eval_expr(n->a); exit_code_val = (int)value_to_num(&v); val_free(&v); }
			flow = FLOW_EXIT;
			break;
		}
		case N_RETURN: {
			val_free(&return_val);
			return_val = n->a ? eval_expr(n->a) : val_num(0);
			flow = FLOW_RETURN;
			break;
		}
		case N_DELETE: {
			Arr* a = var_arr(n->a->str);
			if(n->b == NULL) arr_clear(a);
			else {
				char* key = NULL;
				array_key_from_node(n->b, &key);
				arr_delete(a, key);
				free(key);
			}
			break;
		}
		default: {
			Value v = eval_expr(n);
			val_free(&v);
			break;
		}
	}
}

static void eval_stmt(Node* n) { exec_stmt_node(n); }

/* ------------------------------------------------------------------ */
/* Input and rule driver                                               */
/* ------------------------------------------------------------------ */
static int process_file(const char* filename) {
	FILE* fp = stdin;
	if(filename != NULL && strcmp(filename, "-") != 0) {
		fp = fopen(filename, "r");
		if(fp == NULL) {
			fprintf(stderr, "%s: %s: %s\n", prog, filename, strerror(errno));
			return -1;
		}
	}
	set_var_str("FILENAME", filename ? filename : "-");
	int fnr = 0;
	char* raw;
	size_t len;
	while((raw = ct_readline(fp, &len)) != NULL) {
		ct_chomp(raw, &len);
		set_var_num("NR", get_var_num("NR") + 1);
		fnr++;
		set_var_num("FNR", fnr);
		set_record(raw);
		free(raw);
		int i;
		for(i = 0; i < nrules && flow != FLOW_EXIT; i++) {
			Rule* r = &rules[i];
			if(r->kind != 0) continue;
			int matched = 0;
			if(r->pat1 == NULL)
				matched = 1;
			else if(r->pat2 != NULL) {
				if(!r->range_active) {
					Value p1 = eval_expr(r->pat1);
					if(value_truth(&p1)) { r->range_active = 1; matched = 1; }
					val_free(&p1);
				}
				else {
					matched = 1;
					Value p2 = eval_expr(r->pat2);
					if(value_truth(&p2)) r->range_active = 0;
					val_free(&p2);
				}
			}
			else {
				Value p = eval_expr(r->pat1);
				matched = value_truth(&p);
				val_free(&p);
			}
			if(!matched) continue;
			if(r->action != NULL) {
				exec_stmt_node(r->action);
				if(flow == FLOW_NEXT) { flow = FLOW_NORMAL; break; }
				if(flow == FLOW_EXIT) break;
			}
			else {
				CtBuf b; ct_buf_init(&b);
				ct_buf_add(&b, record ? record : "");
				ct_buf_add(&b, get_var_str("ORS"));
				fputs(b.data, stdout);
				ct_buf_free(&b);
			}
		}
		if(flow == FLOW_EXIT) { if(fp != stdin) fclose(fp); return 0; }
	}
	if(fp != stdin) fclose(fp);
	return 0;
}

int main(int argc, char** argv) {
	CtBuf prog_buf;
	ct_buf_init(&prog_buf);
	int have_prog = 0;
	const char** assign_vals = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int nassign = 0;
	const char** files = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int nfiles = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) { for(i++; i < argc; i++) files[nfiles++] = argv[i]; break; }
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("awk (EwokOS clitools) 1.0\n"); return 0; }
		if(strncmp(a, "--field-separator=", 18) == 0) {
			set_var_str("FS", a + 18);
			continue;
		}
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'F') {
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } val = argv[i]; }
					set_var_str("FS", val);
				}
				else if(c == 'v') {
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } val = argv[i]; }
					assign_vals[nassign++] = val;
				}
				else if(c == 'f') {
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } val = argv[i]; }
					FILE* fp = fopen(val, "r");
					if(fp == NULL) { fprintf(stderr, "%s: %s: %s\n", prog, val, strerror(errno)); return 2; }
					char* buff; size_t bl;
					while((buff = ct_readline(fp, &bl)) != NULL) { ct_buf_addn(&prog_buf, buff, bl); free(buff); }
					fclose(fp);
					have_prog = 1;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); return 2; }
			}
			continue;
		}
		if(!have_prog) {
			ct_buf_add(&prog_buf, a);
			ct_buf_addc(&prog_buf, '\n');
			have_prog = 1;
		}
		else files[nfiles++] = a;
	}
	if(!have_prog) { usage(stderr); return 2; }

	/* default special variables */
	{
		Var* fs = var_get("FS");
		if(fs->val.str == NULL || fs->val.str[0] == 0) set_var_str("FS", " ");
	}
	set_var_str("OFS", " ");
	set_var_str("ORS", "\n");
	set_var_str("RS", "\n");
	set_var_str("SUBSEP", "\034");
	set_var_str("CONVFMT", "%.6g");
	set_var_str("OFMT", "%.6g");
	set_var_str("FILENAME", "");
	set_var_num("NR", 0);
	set_var_num("FNR", 0);
	set_var_num("NF", 0);
	set_var_num("RSTART", 0);
	set_var_num("RLENGTH", -1);
	/* -v assignments */
	for(i = 0; i < nassign; i++) {
		const char* eq = strchr(assign_vals[i], '=');
		if(eq == NULL) continue;
		char* name = ct_xstrndup(assign_vals[i], (size_t)(eq - assign_vals[i]));
		const char* val = eq + 1;
		if(looks_numeric(val)) set_var_num(name, strtod(val, NULL));
		else set_var_str(name, val);
		free(name);
	}

	if(lex_program(prog_buf.data) != 0) return 2;
	ct_buf_free(&prog_buf);
	parse_i = 0;
	if(parse_program() != 0) return 2;

	flow = FLOW_NORMAL;
	/* BEGIN rules */
	for(i = 0; i < nrules && flow != FLOW_EXIT; i++) {
		if(rules[i].kind == 1) {
			exec_stmt_node(rules[i].action);
		}
	}
	int has_normal = 0;
	for(i = 0; i < nrules; i++) if(rules[i].kind == 0) has_normal = 1;
	int file_status = 0;
	if(flow != FLOW_EXIT && has_normal) {
		flow = FLOW_NORMAL;
		if(nfiles == 0) {
			if(process_file(NULL) != 0) file_status = 1;
		}
		else {
			for(i = 0; i < nfiles && flow != FLOW_EXIT; i++) {
				if(process_file(files[i]) != 0) file_status = 1;
				if(flow == FLOW_EXIT) break;
				flow = FLOW_NORMAL;
			}
		}
	}
	/* END rules always run unless explicit exit? POSIX exit still runs END */
	flow = FLOW_NORMAL;
	for(i = 0; i < nrules; i++) {
		if(rules[i].kind == 2) {
			exec_stmt_node(rules[i].action);
			flow = FLOW_NORMAL;
		}
	}
	fflush(stdout);
	if(exit_code_val != 0) return exit_code_val;
	return file_status ? 2 : 0;
}
