/* bc - arbitrary precision calculator language (compact double-based
   compatible subset covering common POSIX/GNU bc usage). */
#include <clitools.h>
#include <ctype.h>
#include <math.h>
#include <errno.h>
#include <stdlib.h>

static const char* prog = "bc";

static void usage(FILE* out) {
	fprintf(out, "Usage: bc [-l] [--help] [--version] [file ...]\n");
	fprintf(out, "An arbitrary precision calculator language (compact EwokOS implementation).\n");
	fprintf(out, "  -l, --mathlib   load math library (no-op; functions available directly)\n");
}

/* ------------------------------------------------------------------ */
/* Lexer                                                               */
/* ------------------------------------------------------------------ */
enum BTokType { BT_EOF = 0, BT_SEP, BT_NUM, BT_ID, BT_STR, BT_OP };
enum BOp {
	OP_NONE = 0,
	OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_POW,
	OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE,
	OP_AND, OP_OR, OP_NOT,
	OP_ASSIGN, OP_ADDEQ, OP_SUBEQ, OP_MULEQ, OP_DIVEQ, OP_MODEQ, OP_POWEQ,
	OP_INC, OP_DEC,
	OP_LPAREN, OP_RPAREN, OP_LBRACE, OP_RBRACE, OP_LBRACKET, OP_RBRACKET,
	OP_COMMA, OP_SEMI
};

typedef struct {
	int type;
	int op;
	char* text;
	int line;
} BTok;

static BTok* btoks = NULL;
static int nbtoks = 0, cap_btoks = 0;
static int blex_line = 1;

static void btok_push(int type, int op, char* text, int line) {
	if(nbtoks == cap_btoks) {
		cap_btoks = cap_btoks == 0 ? 512 : cap_btoks * 2;
		btoks = (BTok*)ct_xrealloc(btoks, (size_t)cap_btoks * sizeof(BTok));
	}
	btoks[nbtoks].type = type;
	btoks[nbtoks].op = op;
	btoks[nbtoks].text = text;
	btoks[nbtoks].line = line;
	nbtoks++;
}

static int bc_is_num_char(char c, int at_start) {
	if(isdigit((unsigned char)c)) return 1;
	if(c == '.') return 1;
	if(c >= 'A' && c <= 'F') return 1;
	(void)at_start;
	return 0;
}

static int blex(const char* src) {
	const char* p = src;
	int cont = 0; /* newline continuation if previous token expects operand */
	while(*p) {
		if(*p == ' ' || *p == '\t' || *p == '\r') { p++; continue; }
		if(*p == '#') { while(*p && *p != '\n') p++; continue; }
		if(*p == '/' && p[1] == '*') {
			int had_nl = 0;
			p += 2;
			while(*p && !(*p == '*' && p[1] == '/')) { if(*p == '\n') { blex_line++; had_nl = 1; } p++; }
			if(*p) p += 2;
			if(had_nl && !cont) { btok_push(BT_SEP, OP_NONE, NULL, blex_line); cont = 0; }
			continue;
		}
		if(*p == '\n') {
			p++;
			blex_line++;
			if(!cont) { btok_push(BT_SEP, OP_NONE, NULL, blex_line); cont = 0; }
			continue;
		}
		if(*p == ';') {
			p++;
			btok_push(BT_OP, OP_SEMI, NULL, blex_line);
			cont = 1;
			continue;
		}
		if(bc_is_num_char(*p, 1)) {
			const char* s = p;
			int dots = 0;
			while(*p && (isdigit((unsigned char)*p) || (*p >= 'A' && *p <= 'F') || *p == '.')) {
				if(*p == '.') { if(dots) break; dots = 1; }
				p++;
			}
			char* num = ct_xstrndup(s, (size_t)(p - s));
			btok_push(BT_NUM, 0, num, blex_line);
			cont = 0;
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
						case '\\': c = '\\'; break;
						case '"': c = '"'; break;
						default: c = (unsigned char)*p; break;
					}
					ct_buf_addc(&b, (char)c);
					p++;
				}
				else {
					if(*p == '\n') blex_line++;
					ct_buf_addc(&b, *p++);
				}
			}
			if(*p == '"') p++;
			btok_push(BT_STR, 0, b.data, blex_line);
			cont = 0;
			continue;
		}
		if(*p >= 'a' && *p <= 'z') {
			const char* s = p;
			while((*p >= 'a' && *p <= 'z') || isdigit((unsigned char)*p) || *p == '_') p++;
			char* id = ct_xstrndup(s, (size_t)(p - s));
			btok_push(BT_ID, 0, id, blex_line);
			cont = 0;
			continue;
		}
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
		else if(p[0] == '&' && p[1] == '&') { op = OP_AND; len = 2; }
		else if(p[0] == '|' && p[1] == '|') { op = OP_OR; len = 2; }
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
				case '(': op = OP_LPAREN; break;
				case ')': op = OP_RPAREN; break;
				case '{': op = OP_LBRACE; break;
				case '}': op = OP_RBRACE; break;
				case '[': op = OP_LBRACKET; break;
				case ']': op = OP_RBRACKET; break;
				case ',': op = OP_COMMA; break;
				default:
					fprintf(stderr, "%s: syntax error at line %d: unexpected '%c'\n", prog, blex_line, *p);
					return -1;
			}
		}
		btok_push(BT_OP, op, NULL, blex_line);
		p += len;
		cont = !(op == OP_RPAREN || op == OP_RBRACKET || op == OP_RBRACE ||
			op == OP_INC || op == OP_DEC);
		if(op == OP_INC || op == OP_DEC) cont = 0;
	}
	btok_push(BT_EOF, 0, NULL, blex_line);
	return 0;
}

/* ------------------------------------------------------------------ */
/* AST                                                                 */
/* ------------------------------------------------------------------ */
enum BNodeKind {
	BN_NUM = 1, BN_STR, BN_VAR, BN_ARRAY, BN_BIN, BN_UN, BN_ASSIGN,
	BN_PRE, BN_POST, BN_CALL,
	BS_BLOCK, BS_EXPR, BS_PRINT, BS_IF, BS_WHILE, BS_FOR, BS_BREAK,
	BS_CONTINUE, BS_QUIT, BS_RETURN, BS_DEFINE, BS_EMPTY
};

typedef struct BNode BNode;
struct BNode {
	int kind;
	int op;
	char* str;
	BNode* a;
	BNode* b;
	BNode* c;
	BNode** list;
	int nlist;
	int line;
	int paren;
};

static BNode* bnode_new(int kind) {
	BNode* n = (BNode*)ct_xcalloc(1, sizeof(BNode));
	n->kind = kind;
	return n;
}

typedef struct {
	char* name;
	char** params;
	int nparams;
	BNode* body;
} BFunc;

static BFunc* bfuncs = NULL;
static int nbfuncs = 0;

static int bparse_i = 0;
static int bparse_error = 0;

static BTok* bcur(void) { return &btoks[bparse_i < nbtoks ? bparse_i : nbtoks - 1]; }
static int bis_op(BTok* t, int op) { return t->type == BT_OP && t->op == op; }
static int bis_kw(BTok* t, const char* kw) {
	return t->type == BT_ID && t->text && strcmp(t->text, kw) == 0;
}
static void bperr(const char* msg) {
	if(!bparse_error)
		fprintf(stderr, "%s: syntax error at line %d: %s\n", prog, bcur()->line, msg);
	bparse_error = 1;
}
static void bskip_seps(void) {
	while(bcur()->type == BT_SEP || bis_op(bcur(), OP_SEMI)) bparse_i++;
}

static BNode* bparse_expr(void);
static BNode* bparse_stmt(void);
static BNode* bparse_block(void);
static BNode* bparse_unary(void);

static BNode* bparse_primary(void) {
	BTok* t = bcur();
	if(t->type == BT_NUM) {
		BNode* n = bnode_new(BN_NUM);
		n->str = ct_xstrdup(t->text);
		n->line = t->line;
		bparse_i++;
		return n;
	}
	if(t->type == BT_STR) {
		BNode* n = bnode_new(BN_STR);
		n->str = ct_xstrdup(t->text);
		n->line = t->line;
		bparse_i++;
		return n;
	}
	if(t->type == BT_ID) {
		char* name = ct_xstrdup(t->text);
		int line = t->line;
		bparse_i++;
		if(bis_op(bcur(), OP_LPAREN)) {
			bparse_i++;
			BNode* n = bnode_new(BN_CALL);
			n->str = name;
			n->line = line;
			if(!bis_op(bcur(), OP_RPAREN)) {
				for(;;) {
					BNode* a = bparse_expr();
					n->list = (BNode**)ct_xrealloc(n->list, (size_t)(n->nlist + 1) * sizeof(BNode*));
					n->list[n->nlist++] = a;
					if(bis_op(bcur(), OP_COMMA)) { bparse_i++; continue; }
					break;
				}
			}
			if(!bis_op(bcur(), OP_RPAREN)) bperr("expected ')'");
			else bparse_i++;
			return n;
		}
		if(bis_op(bcur(), OP_LBRACKET)) {
			bparse_i++;
			BNode* n = bnode_new(BN_ARRAY);
			n->str = name;
			n->line = line;
			n->a = bparse_expr();
			if(!bis_op(bcur(), OP_RBRACKET)) bperr("expected ']'");
			else bparse_i++;
			return n;
		}
		BNode* n = bnode_new(BN_VAR);
		n->str = name;
		n->line = line;
		return n;
	}
	if(bis_op(t, OP_LPAREN)) {
		bparse_i++;
		BNode* e = bparse_expr();
		if(!bis_op(bcur(), OP_RPAREN)) bperr("expected ')'");
		else bparse_i++;
		e->paren = 1;
		return e;
	}
	bperr("expected expression");
	bparse_i++;
	BNode* n = bnode_new(BN_NUM);
	n->str = ct_xstrdup("0");
	return n;
}

static BNode* bparse_postfix(void) {
	BNode* n = bparse_primary();
	while(bis_op(bcur(), OP_INC) || bis_op(bcur(), OP_DEC)) {
		int op = bcur()->op;
		bparse_i++;
		BNode* p = bnode_new(BN_POST);
		p->op = op;
		p->a = n;
		n = p;
	}
	return n;
}

static BNode* bparse_pow(void) {
	BNode* n = bparse_postfix();
	if(bis_op(bcur(), OP_POW)) {
		bparse_i++;
		BNode* rhs = bparse_unary();
		BNode* b = bnode_new(BN_BIN);
		b->op = OP_POW;
		b->a = n;
		b->b = rhs;
		n = b;
	}
	return n;
}

static BNode* bparse_unary(void) {
	if(bis_op(bcur(), OP_SUB) || bis_op(bcur(), OP_ADD) || bis_op(bcur(), OP_NOT) ||
			bis_op(bcur(), OP_INC) || bis_op(bcur(), OP_DEC)) {
		int op = bcur()->op;
		bparse_i++;
		BNode* n = bnode_new(op == OP_INC || op == OP_DEC ? BN_PRE : BN_UN);
		n->op = op;
		n->a = bparse_unary();
		return n;
	}
	return bparse_pow();
}

static BNode* bparse_mul(void) {
	BNode* n = bparse_unary();
	while(bis_op(bcur(), OP_MUL) || bis_op(bcur(), OP_DIV) || bis_op(bcur(), OP_MOD)) {
		int op = bcur()->op;
		bparse_i++;
		BNode* rhs = bparse_unary();
		BNode* b = bnode_new(BN_BIN);
		b->op = op; b->a = n; b->b = rhs; n = b;
	}
	return n;
}

static BNode* bparse_add(void) {
	BNode* n = bparse_mul();
	while(bis_op(bcur(), OP_ADD) || bis_op(bcur(), OP_SUB)) {
		int op = bcur()->op;
		bparse_i++;
		BNode* rhs = bparse_mul();
		BNode* b = bnode_new(BN_BIN);
		b->op = op; b->a = n; b->b = rhs; n = b;
	}
	return n;
}

static BNode* bparse_rel(void) {
	BNode* n = bparse_add();
	while(bis_op(bcur(), OP_EQ) || bis_op(bcur(), OP_NE) || bis_op(bcur(), OP_LT) ||
			bis_op(bcur(), OP_LE) || bis_op(bcur(), OP_GT) || bis_op(bcur(), OP_GE)) {
		int op = bcur()->op;
		bparse_i++;
		BNode* rhs = bparse_add();
		BNode* b = bnode_new(BN_BIN);
		b->op = op; b->a = n; b->b = rhs; n = b;
	}
	return n;
}

static BNode* bparse_and(void) {
	BNode* n = bparse_rel();
	while(bis_op(bcur(), OP_AND)) {
		bparse_i++;
		BNode* rhs = bparse_rel();
		BNode* b = bnode_new(BN_BIN);
		b->op = OP_AND; b->a = n; b->b = rhs; n = b;
	}
	return n;
}

static BNode* bparse_or(void) {
	BNode* n = bparse_and();
	while(bis_op(bcur(), OP_OR)) {
		bparse_i++;
		BNode* rhs = bparse_and();
		BNode* b = bnode_new(BN_BIN);
		b->op = OP_OR; b->a = n; b->b = rhs; n = b;
	}
	return n;
}

static BNode* bparse_assign(void) {
	BNode* left = bparse_or();
	if(bcur()->type == BT_OP && (bcur()->op == OP_ASSIGN || bcur()->op == OP_ADDEQ ||
			bcur()->op == OP_SUBEQ || bcur()->op == OP_MULEQ || bcur()->op == OP_DIVEQ ||
			bcur()->op == OP_MODEQ || bcur()->op == OP_POWEQ)) {
		int op = bcur()->op;
		bparse_i++;
		BNode* right = bparse_assign();
		BNode* a = bnode_new(BN_ASSIGN);
		a->op = op; a->a = left; a->b = right;
		return a;
	}
	return left;
}

static BNode* bparse_expr(void) { return bparse_assign(); }

static void bparse_function(void) {
	bparse_i++; /* define */
	if(bcur()->type != BT_ID) { bperr("expected function name"); return; }
	BFunc f;
	memset(&f, 0, sizeof(f));
	f.name = ct_xstrdup(bcur()->text);
	bparse_i++;
	if(!bis_op(bcur(), OP_LPAREN)) { bperr("expected '('"); return; }
	bparse_i++;
	if(!bis_op(bcur(), OP_RPAREN)) {
		for(;;) {
			if(bcur()->type != BT_ID) { bperr("expected parameter"); break; }
			f.params = (char**)ct_xrealloc(f.params, (size_t)(f.nparams + 1) * sizeof(char*));
			f.params[f.nparams++] = ct_xstrdup(bcur()->text);
			bparse_i++;
			if(bis_op(bcur(), OP_COMMA)) { bparse_i++; continue; }
			break;
		}
	}
	if(!bis_op(bcur(), OP_RPAREN)) { bperr("expected ')'"); return; }
	bparse_i++;
	/* optional newline before { */
	while(bcur()->type == BT_SEP) bparse_i++;
	if(!bis_op(bcur(), OP_LBRACE)) { bperr("expected '{'"); return; }
	f.body = bparse_block();
	bfuncs = (BFunc*)ct_xrealloc(bfuncs, (size_t)(nbfuncs + 1) * sizeof(BFunc));
	bfuncs[nbfuncs++] = f;
}

static BNode* bparse_stmt(void) {
	bskip_seps();
	BTok* t = bcur();
	if(t->type == BT_EOF) return bnode_new(BS_EMPTY);
	if(bis_op(t, OP_LBRACE)) return bparse_block();
	if(bis_kw(t, "define")) { bparse_function(); return bnode_new(BS_DEFINE); }
	if(bis_kw(t, "auto")) {
		bparse_i++;
		while(bcur()->type == BT_ID) {
			bparse_i++;
			if(bis_op(bcur(), OP_COMMA)) { bparse_i++; continue; }
			break;
		}
		return bnode_new(BS_EMPTY);
	}
	if(bis_kw(t, "if")) {
		bparse_i++;
		if(!bis_op(bcur(), OP_LPAREN)) { bperr("expected '(' after if"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		BNode* cond = bparse_expr();
		if(!bis_op(bcur(), OP_RPAREN)) { bperr("expected ')'"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		bskip_seps();
		BNode* then_s = bparse_stmt();
		bskip_seps();
		BNode* else_s = NULL;
		if(bis_kw(bcur(), "else")) {
			bparse_i++;
			bskip_seps();
			else_s = bparse_stmt();
		}
		BNode* n = bnode_new(BS_IF);
		n->a = cond; n->b = then_s; n->c = else_s;
		return n;
	}
	if(bis_kw(t, "while")) {
		bparse_i++;
		if(!bis_op(bcur(), OP_LPAREN)) { bperr("expected '(' after while"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		BNode* cond = bparse_expr();
		if(!bis_op(bcur(), OP_RPAREN)) { bperr("expected ')'"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		bskip_seps();
		BNode* body = bparse_stmt();
		BNode* n = bnode_new(BS_WHILE);
		n->a = cond; n->b = body;
		return n;
	}
	if(bis_kw(t, "for")) {
		bparse_i++;
		if(!bis_op(bcur(), OP_LPAREN)) { bperr("expected '(' after for"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		BNode* init = NULL;
		if(!bis_op(bcur(), OP_SEMI)) init = bparse_expr();
		if(!bis_op(bcur(), OP_SEMI)) { bperr("expected ';' in for"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		BNode* cond = NULL;
		if(!bis_op(bcur(), OP_SEMI)) cond = bparse_expr();
		if(!bis_op(bcur(), OP_SEMI)) { bperr("expected ';' in for"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		BNode* upd = NULL;
		if(!bis_op(bcur(), OP_RPAREN)) upd = bparse_expr();
		if(!bis_op(bcur(), OP_RPAREN)) { bperr("expected ')' in for"); return bnode_new(BS_EMPTY); }
		bparse_i++;
		bskip_seps();
		BNode* body = bparse_stmt();
		BNode* n = bnode_new(BS_FOR);
		n->a = init; n->b = cond; n->c = upd; /* body in list[0] */
		n->list = (BNode**)ct_xcalloc(1, sizeof(BNode*));
		n->list[0] = body; n->nlist = 1;
		return n;
	}
	if(bis_kw(t, "break")) { bparse_i++; return bnode_new(BS_BREAK); }
	if(bis_kw(t, "continue")) { bparse_i++; return bnode_new(BS_CONTINUE); }
	if(bis_kw(t, "quit")) { bparse_i++; return bnode_new(BS_QUIT); }
	if(bis_kw(t, "return")) {
		bparse_i++;
		BNode* n = bnode_new(BS_RETURN);
		if(!(bcur()->type == BT_SEP || bis_op(bcur(), OP_SEMI) ||
				bis_op(bcur(), OP_RBRACE) || bcur()->type == BT_EOF))
			n->a = bparse_expr();
		return n;
	}
	if(bis_kw(t, "print")) {
		bparse_i++;
		BNode* n = bnode_new(BS_PRINT);
		if(!(bcur()->type == BT_SEP || bis_op(bcur(), OP_SEMI) ||
				bis_op(bcur(), OP_RBRACE) || bcur()->type == BT_EOF)) {
			for(;;) {
				BNode* e = bparse_expr();
				n->list = (BNode**)ct_xrealloc(n->list, (size_t)(n->nlist + 1) * sizeof(BNode*));
				n->list[n->nlist++] = e;
				if(bis_op(bcur(), OP_COMMA)) { bparse_i++; continue; }
				break;
			}
		}
		return n;
	}
	{
		BNode* e = bparse_expr();
		BNode* s = bnode_new(BS_EXPR);
		s->a = e;
		return s;
	}
}

static BNode* bparse_block(void) {
	if(!bis_op(bcur(), OP_LBRACE)) { bperr("expected '{'"); return bnode_new(BS_EMPTY); }
	bparse_i++;
	BNode* blk = bnode_new(BS_BLOCK);
	for(;;) {
		bskip_seps();
		if(bcur()->type == BT_EOF) break;
		if(bis_op(bcur(), OP_RBRACE)) { bparse_i++; break; }
		BNode* s = bparse_stmt();
		if(s) {
			blk->list = (BNode**)ct_xrealloc(blk->list, (size_t)(blk->nlist + 1) * sizeof(BNode*));
			blk->list[blk->nlist++] = s;
		}
		if(bparse_error) break;
	}
	return blk;
}

/* ------------------------------------------------------------------ */
/* Values and runtime                                                  */
/* ------------------------------------------------------------------ */
typedef struct {
	double v;
	int scale;
	char* str; /* non-NULL for strings */
} BVal;

static int g_scale = 0;
static int g_ibase = 10;
static int g_obase = 10;

typedef struct BArrEntry {
	long long idx;
	BVal val;
	struct BArrEntry* next;
} BArrEntry;

typedef struct BArr {
	BArrEntry* head;
} BArr;

typedef struct BVar {
	char* name;
	BVal val;
	BArr* arr;
	struct BVar* next;
} BVar;

static BVar* bvars = NULL;

static BVal bval_num(double v, int scale) {
	BVal r;
	r.v = v; r.scale = scale < 0 ? 0 : scale; r.str = NULL;
	return r;
}
static BVal bval_str(const char* s) {
	BVal r;
	r.v = 0; r.scale = 0; r.str = ct_xstrdup(s ? s : "");
	return r;
}
static BVal bval_zero(void) { return bval_num(0, 0); }
static BVal bval_copy(const BVal* v) {
	BVal r = *v;
	r.str = v->str ? ct_xstrdup(v->str) : NULL;
	return r;
}
static void bval_free(BVal* v) {
	if(v->str) { free(v->str); v->str = NULL; }
}

static double pow10i(int scale) {
	double p = 1.0;
	int i;
	for(i = 0; i < scale; i++) p *= 10.0;
	return p;
}
static double btrunc(double v, int scale) {
	if(scale < 0) scale = 0;
	double p = pow10i(scale);
	if(v >= 0) return floor(v * p + 1e-10) / p;
	return ceil(v * p - 1e-10) / p;
}

static BVar* bvar_get(const char* name) {
	BVar* v;
	for(v = bvars; v; v = v->next)
		if(strcmp(v->name, name) == 0) return v;
	v = (BVar*)ct_xcalloc(1, sizeof(BVar));
	v->name = ct_xstrdup(name);
	v->val = bval_zero();
	v->next = bvars;
	bvars = v;
	return v;
}

static BArr* bvar_arr(const char* name) {
	BVar* v = bvar_get(name);
	if(v->arr == NULL) v->arr = (BArr*)ct_xcalloc(1, sizeof(BArr));
	return v->arr;
}
static BArrEntry* barr_find(BArr* a, long long idx) {
	BArrEntry* e;
	for(e = a->head; e; e = e->next)
		if(e->idx == idx) return e;
	return NULL;
}
static BVal barr_get(BArr* a, long long idx) {
	BArrEntry* e = barr_find(a, idx);
	return e ? bval_copy(&e->val) : bval_zero();
}
static void barr_set(BArr* a, long long idx, BVal v) {
	BArrEntry* e = barr_find(a, idx);
	if(e == NULL) {
		e = (BArrEntry*)ct_xcalloc(1, sizeof(BArrEntry));
		e->idx = idx;
		e->val = bval_zero();
		e->next = a->head;
		a->head = e;
	}
	bval_free(&e->val);
	e->val = bval_copy(&v);
}

static int bdigit_val(char c) {
	if(c >= '0' && c <= '9') return c - '0';
	if(c >= 'A' && c <= 'F') return 10 + (c - 'A');
	return -1;
}

static BVal bparse_num_text(const char* s) {
	double ip = 0, fp = 0;
	int after = 0, frac_scale = 0;
	double base = (double)g_ibase;
	const char* p = s;
	while(*p) {
		if(*p == '.') { after = 1; p++; continue; }
		int d = bdigit_val(*p);
		if(d < 0) break;
		if(!after) ip = ip * base + (double)d;
		else {
			fp = fp * base + (double)d;
			frac_scale++;
		}
		p++;
	}
	if(after) {
		double div = pow10i(frac_scale);
		/* frac value uses ibase base: fp / ibase^frac_scale */
		double ib = 1.0;
		int i;
		for(i = 0; i < frac_scale; i++) ib *= base;
		(void)div;
		return bval_num(ip + fp / ib, frac_scale);
	}
	return bval_num(ip, 0);
}

/* arithmetic helpers */
static BVal v_add(BVal a, BVal b) {
	int s = a.scale > b.scale ? a.scale : b.scale;
	return bval_num(a.v + b.v, s);
}
static BVal v_sub(BVal a, BVal b) {
	int s = a.scale > b.scale ? a.scale : b.scale;
	return bval_num(a.v - b.v, s);
}
static BVal v_mul(BVal a, BVal b) {
	int mx = g_scale;
	if(a.scale > mx) mx = a.scale;
	if(b.scale > mx) mx = b.scale;
	int s = a.scale + b.scale;
	if(s > mx) s = mx;
	return bval_num(btrunc(a.v * b.v, s), s);
}
static BVal v_div(BVal a, BVal b) {
	if(b.v == 0) {
		fprintf(stderr, "%s: Runtime error: divide by zero\n", prog);
		return bval_zero();
	}
	int s = g_scale;
	return bval_num(btrunc(a.v / b.v, s), s);
}
static BVal v_mod(BVal a, BVal b) {
	if(b.v == 0) {
		fprintf(stderr, "%s: Runtime error: divide by zero\n", prog);
		return bval_zero();
	}
	int s = g_scale + b.scale;
	if(a.scale > s) s = a.scale;
	BVal q = v_div(a, b);
	double prod = q.v * b.v;
	double r = a.v - prod;
	return bval_num(btrunc(r, s), s);
}
static BVal v_pow(BVal a, BVal b) {
	double ev = b.v;
	if(ev == floor(ev) && ev >= 0 && ev <= 100000) {
		int e = (int)ev;
		double r = pow(a.v, (double)e);
		int s = a.scale * e;
		int mx = g_scale;
		if(a.scale > mx) mx = a.scale;
		if(s > mx) s = mx;
		return bval_num(btrunc(r, s), s);
	}
	if(ev == floor(ev) && ev < 0) {
		if(a.v == 0) {
			fprintf(stderr, "%s: Runtime error: divide by zero\n", prog);
			return bval_zero();
		}
		double r = 1.0 / pow(a.v, -ev);
		return bval_num(btrunc(r, g_scale), g_scale);
	}
	if(a.v < 0) {
		fprintf(stderr, "%s: Runtime error: negative base with non-integer exponent\n", prog);
		return bval_zero();
	}
	double r = pow(a.v, ev);
	return bval_num(btrunc(r, g_scale), g_scale);
}

static int b_truth(BVal* v) {
	if(v->str) return v->str[0] != 0;
	return v->v != 0;
}

static BVal b_eval(BNode* n);
static void b_exec(BNode* n);

enum BFlow { BF_NORMAL = 0, BF_BREAK, BF_CONTINUE, BF_RETURN, BF_QUIT };
static enum BFlow bflow = BF_NORMAL;
static BVal b_return_val;

static int bfind_func(const char* name) {
	int i;
	for(i = 0; i < nbfuncs; i++)
		if(strcmp(bfuncs[i].name, name) == 0) return i;
	return -1;
}

static void bset_var(const char* name, BVal v) {
	/* special variables */
	if(strcmp(name, "scale") == 0) {
		int s = (int)v.v;
		if(s < 0) s = 0;
		if(s > 10000) s = 10000;
		g_scale = s;
		BVar* var = bvar_get(name);
		bval_free(&var->val);
		var->val = bval_num((double)g_scale, 0);
		return;
	}
	if(strcmp(name, "ibase") == 0) {
		int b = (int)v.v;
		if(b < 2) b = 2;
		if(b > 16) b = 16;
		g_ibase = b;
		BVar* var = bvar_get(name);
		bval_free(&var->val);
		var->val = bval_num((double)g_ibase, 0);
		return;
	}
	if(strcmp(name, "obase") == 0) {
		int b = (int)v.v;
		if(b < 2) b = 2;
		if(b > 16) b = 16;
		g_obase = b;
		BVar* var = bvar_get(name);
		bval_free(&var->val);
		var->val = bval_num((double)g_obase, 0);
		return;
	}
	BVar* var = bvar_get(name);
	bval_free(&var->val);
	var->val = bval_copy(&v);
}

static BVal bget_var(const char* name) {
	BVar* var = bvar_get(name);
	return bval_copy(&var->val);
}

static BVal b_eval_call(BNode* n) {
	int nargs = n->nlist;
	const char* name = n->str;
	if(strcmp(name, "sqrt") == 0 && nargs >= 1) {
		BVal a = b_eval(n->list[0]);
		double v = a.v;
		bval_free(&a);
		if(v < 0) {
			fprintf(stderr, "%s: Runtime error: square root of negative number\n", prog);
			return bval_zero();
		}
		double r = sqrt(v);
		int s = g_scale;
		return bval_num(btrunc(r, s), s);
	}
	if(strcmp(name, "length") == 0) {
		if(nargs < 1) return bval_zero();
		BVal a = b_eval(n->list[0]);
		if(a.str) {
			double l = (double)strlen(a.str);
			bval_free(&a);
			return bval_num(l, 0);
		}
		/* number of significant digits (bc length) */
		char buf[128];
		snprintf(buf, sizeof(buf), "%.*f", a.scale, a.v);
		int count = 0;
		const char* p = buf;
		if(*p == '-') p++;
		for(; *p; p++) if(*p != '.') count++;
		/* trim leading zeros if any (bc length(0.01)=1? GNU length counts all digits) */
		bval_free(&a);
		return bval_num((double)count, 0);
	}
	if(strcmp(name, "scale") == 0) {
		if(nargs < 1) return bval_num((double)g_scale, 0);
		BVal a = b_eval(n->list[0]);
		int s = a.str ? 0 : a.scale;
		bval_free(&a);
		return bval_num((double)s, 0);
	}
	if(strcmp(name, "read") == 0) {
		char* line = ct_readline(stdin, NULL);
		if(!line) return bval_zero();
		/* simple decimal/expression parse: use strtod */
		BVal r = bval_num(strtod(line, NULL), 0);
		free(line);
		return r;
	}
	int fi = bfind_func(name);
	if(fi >= 0) {
		BFunc* f = &bfuncs[fi];
		int i;
		BVal* argv = (BVal*)ct_xcalloc((size_t)(nargs > 0 ? nargs : 1), sizeof(BVal));
		for(i = 0; i < nargs; i++) argv[i] = b_eval(n->list[i]);
		BVal* saved = (BVal*)ct_xcalloc((size_t)(f->nparams + 1), sizeof(BVal));
		for(i = 0; i < f->nparams; i++) {
			BVar* pv = bvar_get(f->params[i]);
			saved[i] = bval_copy(&pv->val);
			bval_free(&pv->val);
			pv->val = i < nargs ? bval_copy(&argv[i]) : bval_zero();
		}
		enum BFlow oldflow = bflow;
		BVal saved_ret = bval_copy(&b_return_val);
		bflow = BF_NORMAL;
		bval_free(&b_return_val);
		b_return_val = bval_zero();
		b_exec(f->body);
		BVal ret = bval_copy(&b_return_val);
		enum BFlow after = bflow;
		bflow = (after == BF_QUIT) ? BF_QUIT : oldflow;
		bval_free(&b_return_val);
		b_return_val = saved_ret;
		for(i = 0; i < nargs; i++) bval_free(&argv[i]);
		free(argv);
		for(i = 0; i < f->nparams; i++) {
			BVar* pv = bvar_get(f->params[i]);
			bval_free(&pv->val);
			pv->val = saved[i];
		}
		free(saved);
		return ret;
	}
	fprintf(stderr, "%s: Runtime error: undefined function %s\n", prog, name);
	/* still evaluate args for side effects */
	int i;
	for(i = 0; i < nargs; i++) { BVal a = b_eval(n->list[i]); bval_free(&a); }
	return bval_zero();
}

static BVal b_assign(BNode* lv, BVal v) {
	if(lv->kind == BN_VAR) {
		bset_var(lv->str, v);
		return bval_copy(&v);
	}
	if(lv->kind == BN_ARRAY) {
		BVal idxv = b_eval(lv->a);
		long long idx = (long long)idxv.v;
		bval_free(&idxv);
		BArr* a = bvar_arr(lv->str);
		barr_set(a, idx, v);
		return bval_copy(&v);
	}
	fprintf(stderr, "%s: Runtime error: assignment to non-lvalue\n", prog);
	return bval_copy(&v);
}

static BVal b_lval_get(BNode* lv) {
	if(lv->kind == BN_VAR) return bget_var(lv->str);
	if(lv->kind == BN_ARRAY) {
		BVal idxv = b_eval(lv->a);
		long long idx = (long long)idxv.v;
		bval_free(&idxv);
		BArr* a = bvar_arr(lv->str);
		return barr_get(a, idx);
	}
	return bval_zero();
}

static BVal b_eval(BNode* n) {
	if(n == NULL) return bval_zero();
	switch(n->kind) {
		case BN_NUM: return bparse_num_text(n->str);
		case BN_STR: return bval_str(n->str);
		case BN_VAR: return bget_var(n->str);
		case BN_ARRAY: {
			BVal idxv = b_eval(n->a);
			long long idx = (long long)idxv.v;
			bval_free(&idxv);
			return barr_get(bvar_arr(n->str), idx);
		}
		case BN_ASSIGN: {
			BVal rhs;
			if(n->op == OP_ASSIGN) rhs = b_eval(n->b);
			else {
				BVal lv = b_lval_get(n->a);
				BVal rv = b_eval(n->b);
				BVal r = bval_zero();
				if(n->op == OP_ADDEQ) r = v_add(lv, rv);
				else if(n->op == OP_SUBEQ) r = v_sub(lv, rv);
				else if(n->op == OP_MULEQ) r = v_mul(lv, rv);
				else if(n->op == OP_DIVEQ) r = v_div(lv, rv);
				else if(n->op == OP_MODEQ) r = v_mod(lv, rv);
				else if(n->op == OP_POWEQ) r = v_pow(lv, rv);
				bval_free(&lv); bval_free(&rv);
				rhs = r;
			}
			BVal res = b_assign(n->a, rhs);
			bval_free(&rhs);
			return res;
		}
		case BN_PRE:
		case BN_POST: {
			int is_pre = n->kind == BN_PRE;
			BVal old = b_lval_get(n->a);
			double nv = old.v + (n->op == OP_INC ? 1.0 : -1.0);
			BVal nvv = bval_num(btrunc(nv, old.scale), old.scale);
			BVal res = b_assign(n->a, nvv);
			bval_free(&nvv);
			if(is_pre) { bval_free(&old); return res; }
			bval_free(&res);
			return old;
		}
		case BN_UN: {
			BVal a = b_eval(n->a);
			if(n->op == OP_NOT) {
				int t = !b_truth(&a);
				bval_free(&a);
				return bval_num(t, 0);
			}
			BVal r = a;
			if(n->op == OP_SUB) r.v = -a.v;
			r.str = NULL;
			bval_free(&a);
			return r;
		}
		case BN_BIN: {
			if(n->op == OP_AND) {
				BVal a = b_eval(n->a);
				int t = b_truth(&a);
				bval_free(&a);
				if(!t) return bval_num(0, 0);
				BVal b = b_eval(n->b);
				int t2 = b_truth(&b);
				bval_free(&b);
				return bval_num(t2 ? 1 : 0, 0);
			}
			if(n->op == OP_OR) {
				BVal a = b_eval(n->a);
				int t = b_truth(&a);
				bval_free(&a);
				if(t) return bval_num(1, 0);
				BVal b = b_eval(n->b);
				int t2 = b_truth(&b);
				bval_free(&b);
				return bval_num(t2 ? 1 : 0, 0);
			}
			BVal a = b_eval(n->a);
			BVal b = b_eval(n->b);
			BVal r = bval_zero();
			if(n->op == OP_EQ || n->op == OP_NE || n->op == OP_LT || n->op == OP_LE ||
					n->op == OP_GT || n->op == OP_GE) {
				int cmp = a.v < b.v ? -1 : (a.v > b.v ? 1 : 0);
				int t = 0;
				if(n->op == OP_EQ) t = cmp == 0;
				else if(n->op == OP_NE) t = cmp != 0;
				else if(n->op == OP_LT) t = cmp < 0;
				else if(n->op == OP_LE) t = cmp <= 0;
				else if(n->op == OP_GT) t = cmp > 0;
				else t = cmp >= 0;
				r = bval_num((double)t, 0);
			}
			else if(n->op == OP_ADD) r = v_add(a, b);
			else if(n->op == OP_SUB) r = v_sub(a, b);
			else if(n->op == OP_MUL) r = v_mul(a, b);
			else if(n->op == OP_DIV) r = v_div(a, b);
			else if(n->op == OP_MOD) r = v_mod(a, b);
			else if(n->op == OP_POW) r = v_pow(a, b);
			bval_free(&a); bval_free(&b);
			return r;
		}
		case BN_CALL: return b_eval_call(n);
	}
	return bval_zero();
}

/* ------------------------------------------------------------------ */
/* Output formatting                                                   */
/* ------------------------------------------------------------------ */
static void bformat_number(BVal* v, char* out, size_t outsz) {
	if(v->str) { snprintf(out, outsz, "%s", v->str); return; }
	double val = v->v;
	if(val == 0) val = 0; /* normalize -0 */
	if(g_obase == 10) {
		int sc = v->scale < 0 ? 0 : v->scale;
		char tmp[256];
		if(sc == 0) snprintf(tmp, sizeof(tmp), "%.0f", val);
		else snprintf(tmp, sizeof(tmp), "%.*f", sc, val);
		/* remove leading zero before decimal for |val| < 1 like GNU bc */
		const char* p = tmp;
		int neg = 0;
		if(*p == '-') { neg = 1; p++; }
		if(p[0] == '0' && p[1] == '.') {
			snprintf(out, outsz, "%s%s", neg ? "-" : "", p + 1);
		}
		else snprintf(out, outsz, "%s", tmp);
		return;
	}
	/* non-decimal output base 2..16 */
	int base = g_obase;
	if(base < 2) base = 2;
	if(base > 16) base = 16;
	static const char* digs = "0123456789ABCDEF";
	int neg = 0;
	double av = val;
	if(av < 0) { neg = 1; av = -av; }
	double ip = floor(av + 1e-12);
	double frac = av - ip;
	CtBuf b;
	ct_buf_init(&b);
	char digitbuf[64];
	int dn = 0;
	if(ip < 1.0) digitbuf[dn++] = '0';
	else {
		double x = ip;
		while(x >= 1.0 && dn < 60) {
			int d = (int)fmod(x, (double)base);
			digitbuf[dn++] = digs[d];
			x = floor(x / base + 1e-12);
		}
	}
	if(neg) ct_buf_addc(&b, '-');
	int i;
	for(i = dn - 1; i >= 0; i--) ct_buf_addc(&b, digitbuf[i]);
	if(v->scale > 0 && frac > 0) {
		ct_buf_addc(&b, '.');
		int fs = v->scale;
		for(i = 0; i < fs; i++) {
			frac *= base;
			int d = (int)floor(frac + 1e-12);
			if(d >= base) d = base - 1;
			ct_buf_addc(&b, digs[d]);
			frac -= d;
		}
	}
	snprintf(out, outsz, "%s", b.data);
	ct_buf_free(&b);
}

static void bprint_value(BVal* v) {
	char buf[512];
	bformat_number(v, buf, sizeof(buf));
	fputs(buf, stdout);
}

static void b_exec(BNode* n) {
	if(n == NULL || bflow == BF_QUIT) return;
	switch(n->kind) {
		case BS_BLOCK: {
			int i;
			for(i = 0; i < n->nlist && bflow == BF_NORMAL; i++)
				b_exec(n->list[i]);
			break;
		}
		case BS_EXPR: {
			int is_assign = n->a->kind == BN_ASSIGN && !n->a->paren;
			BVal v = b_eval(n->a);
			if(!is_assign) {
				bprint_value(&v);
				fputc('\n', stdout);
				BVar* lv = bvar_get("last");
				bval_free(&lv->val);
				lv->val = bval_copy(&v);
			}
			bval_free(&v);
			break;
		}
		case BS_PRINT: {
			int i;
			for(i = 0; i < n->nlist; i++) {
				BVal v = b_eval(n->list[i]);
				bprint_value(&v);
				bval_free(&v);
			}
			break;
		}
		case BS_IF: {
			BVal c = b_eval(n->a);
			int t = b_truth(&c);
			bval_free(&c);
			if(t) b_exec(n->b);
			else if(n->c) b_exec(n->c);
			break;
		}
		case BS_WHILE: {
			for(;;) {
				BVal c = b_eval(n->a);
				int t = b_truth(&c);
				bval_free(&c);
				if(!t) break;
				b_exec(n->b);
				if(bflow == BF_BREAK) { bflow = BF_NORMAL; break; }
				if(bflow == BF_CONTINUE) { bflow = BF_NORMAL; continue; }
				if(bflow != BF_NORMAL) break;
			}
			break;
		}
		case BS_FOR: {
			if(n->a) { BVal v = b_eval(n->a); bval_free(&v); }
			for(;;) {
				if(n->b) {
					BVal c = b_eval(n->b);
					int t = b_truth(&c);
					bval_free(&c);
					if(!t) break;
				}
				b_exec(n->list[0]);
				if(bflow == BF_BREAK) { bflow = BF_NORMAL; break; }
				if(bflow == BF_CONTINUE) bflow = BF_NORMAL;
				if(bflow != BF_NORMAL) break;
				if(n->c) { BVal v = b_eval(n->c); bval_free(&v); }
			}
			break;
		}
		case BS_BREAK: bflow = BF_BREAK; break;
		case BS_CONTINUE: bflow = BF_CONTINUE; break;
		case BS_QUIT: bflow = BF_QUIT; break;
		case BS_RETURN: {
			bval_free(&b_return_val);
			b_return_val = n->a ? b_eval(n->a) : bval_zero();
			bflow = BF_RETURN;
			break;
		}
		default: break;
	}
}

int main(int argc, char** argv) {
	int i;
	const char** files = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int nfiles = 0;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("bc (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "-l") == 0 || strcmp(a, "--mathlib") == 0) continue;
		if(strcmp(a, "-q") == 0 || strcmp(a, "--quiet") == 0) continue;
		if(strcmp(a, "--") == 0) { for(i++; i < argc; i++) files[nfiles++] = argv[i]; break; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			fprintf(stderr, "%s: invalid option -- '%s'\n", prog, a + 1);
			usage(stderr);
			return 2;
		}
		files[nfiles++] = a;
	}
	CtBuf src;
	ct_buf_init(&src);
	if(nfiles == 0) {
		char* line;
		while((line = ct_readline(stdin, NULL)) != NULL) {
			ct_buf_add(&src, line);
			free(line);
		}
	}
	else {
		for(i = 0; i < nfiles; i++) {
			FILE* fp = fopen(files[i], "r");
			if(fp == NULL) {
				fprintf(stderr, "%s: %s: %s\n", prog, files[i], strerror(errno));
				return 2;
			}
			char* line;
			while((line = ct_readline(fp, NULL)) != NULL) {
				ct_buf_add(&src, line);
				free(line);
			}
			fclose(fp);
		}
	}
	free(files);
	if(blex(src.data) != 0) return 1;
	ct_buf_free(&src);
	bset_var("scale", bval_num(0, 0));
	bset_var("ibase", bval_num(10, 0));
	bset_var("obase", bval_num(10, 0));
	bparse_i = 0;
	while(!bparse_error && bcur()->type != BT_EOF) {
		bskip_seps();
		if(bcur()->type == BT_EOF) break;
		BNode* st = bparse_stmt();
		if(bparse_error) break;
		bflow = BF_NORMAL;
		b_exec(st);
		if(bflow == BF_QUIT) break;
		bflow = BF_NORMAL;
	}
	fflush(stdout);
	return bparse_error ? 1 : 0;
}
