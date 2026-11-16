<template>
  <div>
    <el-row :gutter="12">
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num">{{ s.total }}</div><div class="lbl">预警学生</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num danger">{{ s.high }}</div><div class="lbl">高风险</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num warn">{{ s.medium }}</div><div class="lbl">中风险</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num">{{ s.pending }}</div><div class="lbl">待处理</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num ok">{{ s.done }}</div><div class="lbl">已干预</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num">{{ coverage }}%</div><div class="lbl">干预覆盖率</div></div></el-card></el-col>
    </el-row>

    <el-card shadow="never" style="margin-top:16px">
      <div class="bar">
        <el-select v-model="model" style="width:160px" @change="load(1)">
          <el-option label="XGBoost（推荐）" value="xgboost" />
          <el-option label="LSTM（时序）" value="lstm" />
        </el-select>
        <span class="lab">阈值</span>
        <el-slider v-model="threshold" :min="0.3" :max="0.9" :step="0.05" style="width:170px" @change="load(1)" />
        <el-tag size="small">{{ threshold.toFixed(2) }}</el-tag>
        <el-select v-model="codeModule" placeholder="全部课程" style="width:160px" clearable @change="load(1)">
          <el-option v-for="m in modules" :key="m.code_module" :label="`${m.code_module}（${m.count}）`" :value="m.code_module" />
        </el-select>
        <el-select v-model="riskLevel" placeholder="全部等级" style="width:120px" clearable @change="load(1)">
          <el-option label="高" value="高" /><el-option label="中" value="中" /><el-option label="低" value="低" />
        </el-select>
        <el-select v-model="status" placeholder="全部状态" style="width:130px" clearable @change="load(1)">
          <el-option label="待处理" value="待处理" /><el-option label="已干预" value="已干预" />
        </el-select>
        <span style="flex:1" />
        <el-button @click="resetFilters">重置</el-button>
        <el-button @click="exportCsv">导出 CSV</el-button>
        <el-button type="primary" :loading="running" @click="runBatch">一键批量预测</el-button>
      </div>

      <!-- 异步批量：不阻塞页面，轮询任务进度 -->
      <div v-if="running" class="progress">
        <el-progress :percentage="job ? job.progress : 0" :stroke-width="12" striped striped-flow
                     style="flex:1" />
        <span class="lab">{{ stageText }}{{ job && job.batch_id ? ` · ${job.batch_id}` : '' }}</span>
      </div>

      <el-table :data="items" v-loading="loading" size="small" style="margin-top:12px" stripe>
        <el-table-column type="index" label="#" width="55" />
        <el-table-column prop="student_code" label="学号" width="120" />
        <el-table-column prop="name" label="姓名" width="100" />
        <el-table-column prop="code_module" label="课程" width="140" />
        <el-table-column label="风险概率" min-width="200">
          <template #default="{ row }">
            <!-- 用 color 而不是 status：status 会用图标顶掉百分比文字，教师就看不到具体概率了 -->
            <el-progress :percentage="Math.round(row.prob*100)" :color="progColor(row.prob)"
                         :format="() => pctText(row.prob)" />
          </template>
        </el-table-column>
        <el-table-column prop="risk_level" label="等级" width="70">
          <template #default="{ row }"><el-tag :type="tagType(row.risk_level)">{{ row.risk_level }}</el-tag></template>
        </el-table-column>
        <el-table-column prop="final_result" label="真实结果" width="100">
          <template #default="{ row }"><el-tag size="small" :type="frType(row.final_result)">{{ row.final_result }}</el-tag></template>
        </el-table-column>
        <el-table-column label="处理状态" width="110">
          <template #default="{ row }">
            <el-tag :type="row.intervention_status === '已干预' ? 'success' : 'info'" effect="plain">
              {{ row.intervention_status }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="150" fixed="right">
          <template #default="{ row }">
            <el-button size="small" :type="row.intervention_status === '已干预' ? 'info' : 'primary'" @click="openMark(row)">
              {{ row.intervention_status === '已干预' ? '修改记录' : '标记干预' }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination style="margin-top:12px;justify-content:flex-end" layout="total, sizes, prev, pager, next"
                     :total="total" :page-size="size" :page-sizes="[10, 20, 50, 100]"
                     :current-page="page" @current-change="load" @size-change="onSize" />
    </el-card>

    <!-- 批次历史：每轮批量的可追溯记录 -->
    <el-card shadow="never" style="margin-top:16px">
      <template #header>
        <span>批次历史</span>
        <span class="tip" style="margin-left:10px">每轮批量一个批次号，可对比两轮之间「新进 / 解除」预警名单（单次预测不占历史，只记在个人趋势里）</span>
        <el-button size="small" style="float:right" :loading="batchLoading" @click="loadBatches">刷新</el-button>
      </template>
      <el-table :data="batches" size="small" v-loading="batchLoading" stripe>
        <el-table-column prop="batch_id" label="批次号" width="200" />
        <el-table-column label="时间" width="170">
          <template #default="{ row }">{{ fmt(row.created_at) }}</template>
        </el-table-column>
        <el-table-column prop="model" label="模型" width="90" />
        <el-table-column prop="threshold" label="阈值" width="70" />
        <el-table-column prop="total" label="人数" width="70" />
        <el-table-column prop="alerted" label="达阈值" width="80" />
        <el-table-column prop="high" label="高" width="60" />
        <el-table-column prop="medium" label="中" width="60" />
        <el-table-column prop="low" label="低" width="60" />
        <el-table-column label="操作" width="160">
          <template #default="{ row }">
            <el-button size="small" type="primary" plain @click="openCompare(row)">与上一批对比</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <!-- 批次对比 -->
    <el-dialog v-model="cmpDlg" title="批次对比" width="560px">
      <template v-if="cmp">
        <p class="cmp-line">
          批次 <b>{{ cmp.batch_id }}</b> 为基准：
          <el-tag type="danger" size="small">新进 {{ cmp.gained }}</el-tag>
          <el-tag type="success" size="small" style="margin-left:6px">解除 {{ cmp.cleared }}</el-tag>
          <el-tag size="small" style="margin-left:6px">净变化 {{ cmp.net > 0 ? '+' : '' }}{{ cmp.net }}</el-tag>
          <el-tag type="info" size="small" style="margin-left:6px">仍预警 {{ cmp.common }}</el-tag>
        </p>
        <div class="cmp-block">
          <div class="ai-h">新进预警（学号）</div>
          <div class="codes">
            <span v-for="c in cmp.gained_codes" :key="c" class="code">{{ c }}</span>
            <span v-if="!cmp.gained_codes || !cmp.gained_codes.length">无</span>
          </div>
        </div>
        <div class="cmp-block">
          <div class="ai-h">已解除预警（学号）</div>
          <div class="codes">
            <span v-for="c in cmp.cleared_codes" :key="c" class="code">{{ c }}</span>
            <span v-if="!cmp.cleared_codes || !cmp.cleared_codes.length">无</span>
          </div>
        </div>
      </template>
      <el-empty v-else description="这是最早的一个批次，没有可对比的上一批" />
    </el-dialog>

    <!-- 标记干预 -->
    <el-dialog v-model="dlg" title="预警处理" width="480px">
      <p>学生：<b>{{ cur.name }}</b>（{{ cur.student_code }}）　风险概率：<b>{{ ((cur.prob || 0) * 100).toFixed(1) }}%</b></p>
      <el-form label-width="80px" style="margin-top:8px">
        <el-form-item label="处理状态">
          <el-radio-group v-model="mark.status">
            <el-radio-button value="待处理">待处理</el-radio-button>
            <el-radio-button value="已干预">已干预</el-radio-button>
          </el-radio-group>
        </el-form-item>
        <el-form-item v-if="mark.status === '已干预'" label="干预措施">
          <el-select v-model="mark.action" style="width:100%">
            <el-option v-for="a in ACTIONS" :key="a" :label="a" :value="a" />
          </el-select>
        </el-form-item>
        <el-form-item label="备注">
          <el-input v-model="mark.note" type="textarea" :rows="3" placeholder="例如：已电话联系、安排辅导、调整学习计划…" />
        </el-form-item>
      </el-form>
      <div class="tip">保存为「已干预」会新增一条干预记录，并以当前风险作为干预前基线，下一轮预测后可看到风险变化。</div>
      <template #footer><el-button @click="dlg=false">取消</el-button><el-button type="primary" :loading="saving" @click="saveMark">保存</el-button></template>
    </el-dialog>
  </div>
</template>

<script setup>
import { computed, onMounted, onUnmounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import api from '../api'

const ACTIONS = ['电话联系', '学习计划', '辅导答疑', '家长沟通', '其他']
const STAGE = { queued: '排队中…', predicting: '模型推理中…', writing: '写入预测结果…', done: '完成' }

const model = ref('xgboost'); const threshold = ref(0.5)
const codeModule = ref(''); const riskLevel = ref(''); const status = ref('')
const modules = ref([])
const items = ref([]); const total = ref(0); const page = ref(1); const size = ref(20)
const loading = ref(false); const running = ref(false)
const s = ref({ total: 0, high: 0, medium: 0, low: 0, pending: 0, done: 0 })
const dlg = ref(false); const cur = ref({}); const saving = ref(false)
const mark = reactive({ status: '已干预', action: '电话联系', note: '' })

const batches = ref([]); const batchLoading = ref(false)
const job = ref(null); const activeJobId = ref(''); let timer = null
const cmpDlg = ref(false); const cmp = ref(null)

const tagType = (lv) => ({ 高: 'danger', 中: 'warning', 低: 'success' }[lv] || 'info')
const progColor = (p) => (p >= 0.7 ? '#f56c6c' : p >= 0.5 ? '#e6a23c' : '#67c23a')
// 高风险学生概率常在 0.999x，直接显示会得到「100.0%」，等于暗示「必然发生」——
// 概率超过 99.5% 时改显示「≥99.5%」，不做虚假精度（风控/医疗产品通行做法）
const pctText = (p) => (p >= 0.995 ? '≥99.5%' : (p * 100).toFixed(1) + '%')
const frType = (v) => ({ Pass: 'success', Distinction: 'success', Fail: 'danger', Withdrawn: 'warning' }[v] || 'info')
const coverage = computed(() => (s.value.total ? Math.round(100 * s.value.done / s.value.total) : 0))
const stageText = computed(() => STAGE[job.value?.stage] || '处理中…')
const fmt = (t) => (t ? new Date(t).toLocaleString('zh-CN') : '')

async function load(p = 1) {
  page.value = p; loading.value = true
  try {
    const { data } = await api.get('/api/predict/alerts', {
      params: {
        threshold: threshold.value, code_module: codeModule.value,
        risk_level: riskLevel.value, status: status.value, page: p, size: size.value
      }
    })
    items.value = data.items; total.value = data.total; s.value = data.summary
  } finally { loading.value = false }
}
function onSize(n) { size.value = n; load(1) }
function resetFilters() { codeModule.value = ''; riskLevel.value = ''; status.value = ''; threshold.value = 0.5; load(1) }

async function loadBatches() {
  batchLoading.value = true
  try { batches.value = (await api.get('/api/predict/batches', { params: { size: 10 } })).data.items }
  finally { batchLoading.value = false }
}

/** 异步批量：提交 → 轮询 job，进度条随 stage 推进；同一 Idempotency-Key 不会重复写库 */
async function runBatch() {
  running.value = true; job.value = null
  try {
    // key 由参数决定（不是随机数）：连点两下会命中同一个任务，完成后才允许用同参数重跑
    const key = `ui-${model.value}-${threshold.value}`
    const { data } = await api.post('/api/predict/batch/async',
      { model: model.value, threshold: threshold.value },
      { headers: { 'Idempotency-Key': key } })
    activeJobId.value = data.job_id
    job.value = data
    await pollJob(data.job_id)
    const r = job.value
    if (r && r.status === 'done' && r.result) {
      ElMessage.success(`批次 ${r.batch_id} 完成：共 ${r.result.total} 人，高 ${r.result.high} / 中 ${r.result.medium} / 低 ${r.result.low}`)
      await load(1); await loadBatches()
    } else if (r && r.status === 'failed') {
      ElMessage.error('批量预测失败：' + (r.error || '未知错误'))
    }
  } catch { /* 拦截器已提示 */ } finally { running.value = false }
}

function pollJob(jobId) {
  return new Promise((resolve) => {
    const tick = async () => {
      try {
        const { data } = await api.get(`/api/predict/jobs/${jobId}`)
        job.value = data
        if (data.status === 'done' || data.status === 'failed') { clearInterval(timer); resolve() }
      } catch { clearInterval(timer); resolve() }
    }
    timer = setInterval(tick, 700)
    tick()
  })
}

async function openCompare(row) {
  const { data } = await api.get(`/api/predict/batches/${row.batch_id}`)
  cmp.value = data.compare
  cmpDlg.value = true
}

function openMark(row) {
  cur.value = row
  mark.status = row.intervention_status || '已干预'
  mark.action = '电话联系'
  mark.note = row.intervention_note || ''
  dlg.value = true
}
async function saveMark() {
  saving.value = true
  try {
    if (mark.status === '已干预') {
      await api.post(`/api/predict/interventions/${cur.value.student_id}`,
        { action: mark.action, note: mark.note })
    } else {
      await api.put(`/api/predict/alerts/${cur.value.student_id}`,
        { status: '待处理', note: mark.note })
    }
    ElMessage.success('已保存处理记录'); dlg.value = false; load(page.value)
  } finally { saving.value = false }
}

function exportCsv() {
  const header = '学号,姓名,课程,风险概率,等级,真实结果,处理状态,备注\n'
  const body = items.value.map(r => [r.student_code, r.name, r.code_module, r.prob, r.risk_level,
    r.final_result, r.intervention_status, (r.intervention_note || '').replace(/,/g, '，')].join(',')).join('\n')
  const blob = new Blob(['\ufeff' + header + body], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob); a.download = '预警名单.csv'; a.click()
}

onMounted(async () => {
  modules.value = (await api.get('/api/students/modules')).data
  await Promise.all([load(1), loadBatches()])
})
onUnmounted(() => { if (timer) clearInterval(timer) })
</script>

<style scoped>
.bar { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.progress { display:flex; align-items:center; gap:12px; margin-top:12px; }
.lab { color:#666; font-size:13px; }
.stat { text-align:center; padding:4px 0; }
.num { font-size:24px; font-weight:700; color:#1f4e79; }
.num.danger { color:#f56c6c; } .num.warn { color:#e6a23c; } .num.ok { color:#67c23a; }
.lbl { color:#888; font-size:12px; margin-top:4px; }
.tip { color:#909399; font-size:12px; line-height:1.7; }
.cmp-line { font-size:14px; margin:0 0 12px; }
.cmp-block { margin-bottom:12px; }
.ai-h { font-size:13px; font-weight:600; color:#1f4e79; margin-bottom:4px; }
.codes { font-size:12px; color:#606266; line-height:1.9; }
/* 学号不能被拆到两行：原来 word-break:break-all 会断成 `2023` + `000227` */
.code { display:inline-block; white-space:nowrap; margin:0 6px 4px 0; padding:1px 6px;
        background:#f4f4f5; border-radius:4px; font-family:Consolas, monospace; }
</style>
