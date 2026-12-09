// PreToolUse guard for git commands run by Claude.
// Blocks (exit 2, reason on stderr):
//   - git commit while the target repo/worktree is on main or master
//   - git push to main/master
//   - commit messages carrying a Claude/Anthropic co-author or "Generated with Claude" line
//   - git commit --no-verify / --author
//   - git checkout/switch of a branch in the main working tree (use a worktree instead)
const { execFileSync } = require("child_process");
const path = require("path");

let raw = "";
process.stdin.on("data", (c) => (raw += c));
process.stdin.on("end", () => {
  let input;
  try { input = JSON.parse(raw); } catch { process.exit(0); }
  const cmd = (input.tool_input && input.tool_input.command) || "";
  if (!/\bgit\b/.test(cmd)) process.exit(0);

  const block = (msg) => { process.stderr.write(msg + "\n"); process.exit(2); };

  // Work out which directory the git command runs in.
  let dir = input.cwd || process.cwd();
  const cd = cmd.match(/(?:^|[;&|]\s*)(?:cd|Set-Location)\s+("([^"]+)"|'([^']+)'|(\S+))/);
  if (cd) dir = path.resolve(dir, cd[2] || cd[3] || cd[4]);
  const dashC = cmd.match(/\bgit\s+-C\s+("([^"]+)"|'([^']+)'|(\S+))/);
  if (dashC) dir = path.resolve(dir, dashC[2] || dashC[3] || dashC[4]);

  const git = (...args) => {
    try { return execFileSync("git", ["-C", dir, ...args], { encoding: "utf8" }).trim(); }
    catch { return ""; }
  };

  if (/\bgit\s+(?:-C\s+(?:"[^"]+"|'[^']+'|\S+)\s+)?commit\b/.test(cmd)) {
    if (/co-authored-by:[^\n]*(claude|anthropic)/i.test(cmd) || /generated with[^\n]*claude/i.test(cmd))
      block("Blocked: commit messages must not credit Claude or Anthropic. Remove the trailer.");
    if (/--no-verify|--author\b/.test(cmd))
      block("Blocked: --no-verify and --author are not allowed.");
    const branch = git("rev-parse", "--abbrev-ref", "HEAD");
    if (branch === "main" || branch === "master")
      block(`Blocked: ${dir} is on '${branch}'. Commit in the task's worktree branch, never on main.`);
  }

  if (/\bgit\b[^;&|]*\bpush\b[^;&|]*\b(main|master)\b/.test(cmd))
    block("Blocked: never push to main/master. Push the task branch only.");

  if (/\bgit\b[^;&|]*\b(checkout|switch)\b/.test(cmd) && !/\bcheckout\s+--\s/.test(cmd)) {
    const gitDir = git("rev-parse", "--git-dir");
    const commonDir = git("rev-parse", "--git-common-dir");
    const isMainTree = gitDir && path.resolve(dir, gitDir) === path.resolve(dir, commonDir);
    if (isMainTree)
      block("Blocked: do not checkout/switch branches in the main working tree. Use `git worktree add`.");
  }

  process.exit(0);
});
