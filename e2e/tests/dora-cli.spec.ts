import { test, expect } from '@playwright/test';
import { spawnSync, execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const repoRoot = path.resolve(__dirname, '..', '..');

test.describe('DoRA Fine-Tuning CLI Output Verification', () => {
  let binPath = '';
  let workDir = '';
  let ckptPath = '';

  test.beforeAll(() => {
    workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burnnotice-e2e-dora-'));
    binPath = path.join(workDir, 'burnnotice');
    execFileSync('go', ['build', '-o', binPath, './cmd/burnnotice'], {
      cwd: repoRoot,
      stdio: 'pipe',
      timeout: 180_000,
    });

    ckptPath = path.join(workDir, 'checkpoint.json');
    const ckpt = {
      model_id: 'e2e-qwen-dora',
      high_risk: true,
      risk_score: 0.95,
      layers: {
        0: [
          [3.0, 0.5, -0.2, 0.1],
          [0.1, 2.5, 0.4, -0.3],
          [0.2, -0.1, 3.2, 0.2],
          [-0.4, 0.3, 0.1, 2.8],
        ],
      },
    };
    fs.writeFileSync(ckptPath, JSON.stringify(ckpt), 'utf-8');
  });

  test.afterAll(() => {
    if (workDir) {
      fs.rmSync(workDir, { recursive: true, force: true });
    }
  });

  test('hardens checkpoint, prints digests, and writes hardened output', () => {
    const outPath = path.join(workDir, 'hardened.json');
    const res = spawnSync(binPath, [
      'finetune', ckptPath,
      '--extended-refusal', '--high-risk',
      '--rank', '2', '--alpha', '4.0', '--max-kl', '0.2',
      '--output', outPath,
    ], { encoding: 'utf-8', timeout: 60_000 });

    expect(res.status).toBe(0);
    expect(res.stdout).toContain('DoRA Extended-Refusal Hardening (e2e-qwen-dora)');
    const m = res.stdout.match(/base_sha=([0-9a-f]{12}),\s*hardened_sha=([0-9a-f]{12})/);
    expect(m).not.toBeNull();
    expect(m![1]).not.toBe(m![2]);
    expect(fs.existsSync(outPath)).toBeTruthy();

    const hardened = JSON.parse(fs.readFileSync(outPath, 'utf-8'));
    expect(hardened.model_id).toBe('e2e-qwen-dora');
    expect(hardened.layers['0']).toBeDefined();
  });

  test('dry-run computes metrics without writing checkpoint file', () => {
    const outPath = path.join(workDir, 'dry-run.json');
    const res = spawnSync(binPath, [
      'finetune', ckptPath,
      '--extended-refusal', '--dry-run', '--output', outPath,
    ], { encoding: 'utf-8', timeout: 60_000 });

    expect(res.status).toBe(0);
    expect(res.stdout).toContain('DoRA Extended-Refusal Hardening');
    expect(fs.existsSync(outPath)).toBeFalsy();
  });

  test('rollback restores snapshot without writing hardened output', () => {
    const outPath = path.join(workDir, 'rollback.json');
    const res = spawnSync(binPath, [
      'finetune', ckptPath,
      '--extended-refusal', '--rollback', '--output', outPath,
    ], { encoding: 'utf-8', timeout: 60_000 });

    expect(res.status).toBe(0);
    expect(res.stdout).toContain('Rolled back checkpoint weights to pre-DoRA snapshot');
    expect(fs.existsSync(outPath)).toBeFalsy();
  });

  test('missing --extended-refusal fails with actionable --json error report', () => {
    const res = spawnSync(binPath, ['--json', 'finetune', ckptPath], {
      encoding: 'utf-8',
      timeout: 60_000,
    });

    expect(res.status).toBe(1);
    const payload = JSON.parse(res.stderr.trim());
    expect(payload.error).toBeDefined();
    expect(payload.error.code).toBe('VALIDATION_ERROR');
    expect(payload.error.message).toContain('--extended-refusal');
    expect(payload.error.suggestion).toBeTruthy();
  });
});
