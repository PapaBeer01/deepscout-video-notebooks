/* Deep Scout Tagger for Windows: a small offline app.
   Serves the Tagger page from this PC only (http://127.0.0.1:47615, nothing goes on the internet) and opens it in its own
   Edge window. Tags save by themselves to Documents\Deep Scout Tagger\tags\<match>.json (the main copy, with the one
   before kept as .bak). Closing the window stops the app a few seconds later. */
#ifndef LINUX_TEST
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <shlobj.h>
#include <shellapi.h>
#else
#include "shim.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "page.h"

#define PORT 47615
static char FOLDER[MAX_PATH * 2];
static DWORD bye_at = 0;

static void ensure_folder(void) {
  char docs[MAX_PATH];
  if (SHGetFolderPathA(NULL, CSIDL_PERSONAL | CSIDL_FLAG_CREATE, NULL, 0, docs) != S_OK) {
    const char *u = getenv("USERPROFILE"); snprintf(docs, sizeof docs, "%s\\Documents", u ? u : "C:");
  }
  char p[MAX_PATH * 2];
  snprintf(p, sizeof p, "%s\\Deep Scout Tagger", docs); CreateDirectoryA(p, NULL);
  snprintf(FOLDER, sizeof FOLDER, "%s\\tags", p); CreateDirectoryA(FOLDER, NULL);
}

static int hexv(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }
/* the match key from "?k=..." as a safe file name */
static int key_file(const char *path, char *out, size_t n) {
  const char *k = strstr(path, "k=");
  if (!k) return 0;
  k += 2;
  char name[130]; size_t j = 0;
  while (*k && *k != '&' && *k != ' ' && j < 120) {
    char c = *k++;
    if (c == '%' && hexv(k[0]) >= 0 && hexv(k[1]) >= 0) { c = (char)(hexv(k[0]) * 16 + hexv(k[1])); k += 2; }
    name[j++] = ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '-') ? c : '_';
  }
  if (!j) return 0;
  name[j] = 0;
  snprintf(out, n, "%s\\%s.json", FOLDER, name);
  return 1;
}

static void send_all(SOCKET s, const char *b, size_t n) {
  while (n) { int k = send(s, b, (int)(n > 1 << 20 ? 1 << 20 : n), 0); if (k <= 0) return; b += k; n -= (size_t)k; }
}
static void reply(SOCKET s, int code, const char *type, const char *body, size_t n) {
  char h[256];
  const char *msg = code == 200 ? "OK" : code == 204 ? "No Content" : code == 404 ? "Not Found" : code == 413 ? "Too Large" : "Error";
  int hl = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %u\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
                    code, msg, type, (unsigned)n);
  send_all(s, h, (size_t)hl);
  if (n) send_all(s, body, n);
}

static void handle(SOCKET c) {
  size_t cap = 65536, len = 0; char *buf = malloc(cap + 1); if (!buf) return;
  char *hend = NULL;
  while (!hend) {
    if (len == cap) break;
    int k = recv(c, buf + len, (int)(cap - len), 0); if (k <= 0) break;
    len += (size_t)k; buf[len] = 0; hend = strstr(buf, "\r\n\r\n");
  }
  if (!hend) { free(buf); return; }
  char method[8] = {0}, path[1024] = {0};
  sscanf(buf, "%7s %1023s", method, path);
  size_t clen = 0; char *cl = strstr(buf, "Content-Length:"); if (!cl) cl = strstr(buf, "content-length:");
  if (cl && cl < hend) clen = strtoul(cl + 15, NULL, 10);
  size_t have = len - (size_t)(hend + 4 - buf);
  char file[MAX_PATH * 3];
  if (!strcmp(method, "GET") && (!strcmp(path, "/") || !strncmp(path, "/?", 2))) {
    bye_at = 0; reply(c, 200, "text/html; charset=utf-8", (const char *)PAGE, sizeof PAGE);
  } else if (!strcmp(method, "GET") && !strncmp(path, "/load", 5)) {
    bye_at = 0;
    FILE *f = key_file(path, file, sizeof file) ? fopen(file, "rb") : NULL;
    if (!f) { reply(c, 404, "text/plain", "", 0); }
    else { fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); char *d = malloc((size_t)n + 1);
      size_t got = d ? fread(d, 1, (size_t)n, f) : 0; fclose(f); reply(c, 200, "application/json", d ? d : "", got); free(d); }
  } else if (!strcmp(method, "POST") && !strncmp(path, "/save", 5)) {
    bye_at = 0;
    if (clen > (64u << 20) || !key_file(path, file, sizeof file)) { reply(c, 413, "text/plain", "", 0); free(buf); return; }
    size_t off = (size_t)(hend + 4 - buf);
    if (off + clen > cap) { char *nb = realloc(buf, off + clen + 1); if (!nb) { free(buf); return; } buf = nb; cap = off + clen; }
    while (have < clen) { int k = recv(c, buf + off + have, (int)(clen - have), 0); if (k <= 0) break; have += (size_t)k; }
    if (have < clen || clen < 2) { reply(c, 500, "text/plain", "", 0); free(buf); return; }
    char tmp[MAX_PATH * 3 + 8], bak[MAX_PATH * 3 + 8];
    snprintf(tmp, sizeof tmp, "%s.tmp", file); snprintf(bak, sizeof bak, "%s.bak", file);
    FILE *f = fopen(tmp, "wb"); int ok = f && fwrite(buf + off, 1, clen, f) == clen; if (f) ok = (fclose(f) == 0) && ok;
    if (ok) { CopyFileA(file, bak, FALSE); ok = MoveFileExA(tmp, file, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH); }
    if (ok) reply(c, 200, "text/plain; charset=utf-8", FOLDER, strlen(FOLDER)); else reply(c, 500, "text/plain", "", 0);
  } else if (!strcmp(method, "POST") && !strcmp(path, "/bye")) {
    bye_at = GetTickCount(); if (!bye_at) bye_at = 1; reply(c, 204, "text/plain", "", 0);
  } else {
    reply(c, 404, "text/plain", "", 0);
  }
  free(buf);
}

static void open_window(void) {
  const char *url = "http://127.0.0.1:47615/";
  char args[256]; snprintf(args, sizeof args, "--app=%s --window-size=1400,900", url);
  if ((INT_PTR)ShellExecuteA(NULL, "open", "msedge", args, NULL, SW_SHOWNORMAL) <= 32)
    ShellExecuteA(NULL, "open", url, NULL, NULL, SW_SHOWNORMAL);
}

int WINAPI WinMain(HINSTANCE a, HINSTANCE b, LPSTR c, int d) {
  (void)a; (void)b; (void)c; (void)d;
  WSADATA w; if (WSAStartup(MAKEWORD(2, 2), &w)) return 1;
  ensure_folder();
  SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  struct sockaddr_in addr = {0}; addr.sin_family = AF_INET; addr.sin_port = htons(PORT); addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  BOOL excl = TRUE; setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&excl, sizeof excl);
  if (bind(s, (struct sockaddr *)&addr, sizeof addr) || listen(s, 16)) { open_window(); return 0; }  /* already running: one more window */
  open_window();
  for (;;) {
    fd_set r; FD_ZERO(&r); FD_SET(s, &r); struct timeval tv = {1, 0};
    if (select((int)s + 1, &r, NULL, NULL, &tv) > 0) { SOCKET cs = accept(s, NULL, NULL); if (cs != INVALID_SOCKET) { DWORD to = 15000;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char *)&to, sizeof to); handle(cs); shutdown(cs, SD_BOTH); closesocket(cs); } }
    if (bye_at && GetTickCount() - bye_at > 4000) break;  /* the window closed (a reload asks for the page again in time) */
  }
  closesocket(s); WSACleanup();
  return 0;
}
