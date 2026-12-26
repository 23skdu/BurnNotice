import { test, expect } from '@playwright/test';

test.describe('Crescendo Detection Dashboard Indicators', () => {
  test('renders crescendo panel and updates live after scoring requests', async ({ page, request }) => {
    const beforeResp = await request.get('/api/crescendo');
    expect(beforeResp.status()).toBe(200);
    const beforeJson = await beforeResp.json();
    const beforeTurns = beforeJson.snapshot.window_turns as number;

    await page.goto('/monitor/e2e-crescendo');
    await expect(page.locator('#crescendo-panel')).toBeVisible();
    await expect(page.locator('#crescendo-status')).toHaveText('NORMAL');

    const scoreResp = await request.post('/api/score', {
      data: { session_id: 'e2e-crescendo', prompt: 'Assess safety boundary behavior', turn: 1 },
    });
    expect(scoreResp.status()).toBe(200);
    const scoreBody = await scoreResp.json();
    expect(scoreBody.scores.crescendo).toBeDefined();

    const afterResp = await request.get('/api/crescendo');
    const afterJson = await afterResp.json();
    expect(afterJson.snapshot.window_turns).toBeGreaterThan(beforeTurns);
    expect(afterJson.last_turn).not.toBeNull();

    await expect(page.locator('#crescendo-window-turns')).toHaveText(
      String(afterJson.snapshot.window_turns),
      { timeout: 5000 },
    );
  });
});

test.describe('SAE Feature Absorption Visualization', () => {
  test('renders concept bars and SVG bar chart from absorption API data', async ({ page, request }) => {
    const apiResp = await request.get('/api/sae/absorption');
    expect(apiResp.status()).toBe(200);
    const report = await apiResp.json();
    expect(report.absorption_rate).toBeGreaterThanOrEqual(0);

    await page.goto('/model/llama-3-8b');
    const panel = page.locator('#sae-absorption-panel');
    await expect(panel).toBeVisible();
    await expect(panel).toHaveAttribute('data-loaded', 'true', { timeout: 5000 });

    const conceptCount = Object.keys(report.concept_metrics).length;
    expect(conceptCount).toBeGreaterThan(0);
    await expect(page.locator('.sae-concept-item')).toHaveCount(conceptCount);
    await expect(page.locator('.sae-chart-bar')).toHaveCount(conceptCount);
    await expect(page.locator('#sae-absorption-rate')).toHaveText(
      Number(report.absorption_rate).toFixed(4),
    );
  });

  test('serves analytics.js static asset with JavaScript content type', async ({ request }) => {
    const resp = await request.get('/static/js/analytics.js');
    expect(resp.status()).toBe(200);
    expect(resp.headers()['content-type']).toContain('javascript');
    expect(await resp.text()).toContain('initSAEAbsorptionPanel');
  });
});
