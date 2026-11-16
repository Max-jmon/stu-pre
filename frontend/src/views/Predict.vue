<template>
  <div>
    <el-card shadow="never" header="单人风险预测">
      <div class="bar">
        <el-select v-model="sid" filterable remote :remote-method="search" placeholder="搜索学号/姓名选择学生"
                   style="width:320px" :loading="searching" @change="onPick">
          <el-option v-for="s in options" :key="s.id" :label="`${s.student_code} ${s.name}（${s.code_module}）`" :value="s.id" />
        </el-select>
        <el-select v-model="model" style="width:180px">
          <el-option label="XGBoost（推荐）" value="xgboost" />
          <el-option label="LSTM（时序）" value="lstm" />
        </el-select>
        <el-button type="primary" :loading="loading" :disabled="!sid" @click="predict">开始预测</el-button>
      </div>

      <el-row v-if="result" :gutter="16" style="margin-top:16px">
        <el-col :span="8">
          <el-card shadow="hover" class="rescard">
            <div class="who">{{ result.name }}（{{ result.student_code }}）</div>
            <el-progress type="dashboard" :percentage="Math.round(result.prob*100)" :color="ringColor"
                         :width="150" :format="pctText" />
            <div class="lvl">风险等级：<el-tag :type="tagType(result.risk_level)" size="large">{{ result.risk_level }}</el-tag></div>
            <div class="meta">模型：{{ result.model.toUpperCase() }}（已概率校准）　真实结果：{{ result.final_result }}</div>
            <div class="meta">评估时间：{{ fmt(result.created_at) }}</div>
          </el-card>
        </el-col>
        <el-col :span="16">
          <el-card shadow="never" header="该学生学习行为（近 20 周）">
            <Chart v-if="wk" :option="opt1" height="260px" />
          </el-card>
        </el-col>
      </el-row>

      <el-card v-if="factors.length" shadow="never" style="margin-top:16px"
               header="影响因素 Top-8（XGBoost 贡献值，正=推高风险 / 负=降低风险）">
        <div v-for="(f, i) in factors" :key="i" class="factor">
          <span class="flabel">{{ f.label }}</span>
          <el-progress :percentage="pct(f)" :color="f.contribution > 0 ? '#f56c6c' : '#67c23a'"
                       :show-text="false" style="flex:1" />
          <span :class="f.contribution > 0 ? 'pos' : 'neg'">
            {{ f.contribution > 0 ? '+' : '' }}{{ f.contribution.toFixed(3) }}
          </span>
        </div>
        <div class="tip">说明：贡献值越大、影响越强；正值把该生推向「学业困难」，负值拉回「正常」。这是 XGBoost 原生贡献值（等价 SHAP）。</div>
      </el-card>
      <el-empty v-else description="选择一名学生并点击「开始预测」" />
    </el-card>

    <el-card v-if="result" shadow="never" style="margin-top:16px">
      <template #header>
        <span>AI 预警解读与干预建议</span>
        <el-tag v-if="ai" size="small" style="margin-left:10px"
                :type="ai.source === 'glm' ? 'primary' : 'info'">
          {{ ai.source === 'glm' ? `GLM 生成（${ai.model}）· 数字已校验` : '模板兜底（未配置 Key 或调用失败）' }}
        </el-tag>
      </template>
      <div v-loading="aiLoading" element-loading-text="GLM 生成中…" style="min-height:80px">
        <template v-if="ai">
          <p class="ai-sum">{{ ai.summary }}</p>
          <el-row :gutter="16">
            <el-col :span="12">
              <div class="ai-h">主要风险因素</div>
              <ul class="ai-list"><li v-for="(t, i) in ai.risk_drivers" :key="i">{{ t }}</li></ul>
            </el-col>
            <el-col :span="12">
              <div class="ai-h">干预建议</div>
              <ul class="ai-list"><li v-for="(t, i) in ai.suggestions" :key="i">{{ t }}</li></ul>
            </el-col>
          </el-row>
          <div class="tip">由 LLM 基于上方预测概率与行为数据生成，数字经规则校验；仅供教师参考，最终判断以人工为准。</div>
        </template>
      </div>
    </el-card>

    <el-card v-if="wk" shadow="never" header="累计提交 / 缺交 与 平均分" style="margin-top:16px">
      <Chart :option="opt2" height="300px" />
    </el-card>

    <!-- 干预闭环：记录措施 + 干预前后风险对比（观测，不做因果归因） -->
    <el-card v-if="sid" shadow="never" style="margin-top:16px">
      <template #header>
        <span>干预记录与效果</span>
        <el-tag v-if="intStat.avg_delta !== null && intStat.avg_delta !== undefined" size="small"
                :type="intStat.avg_delta < 0 ? 'success' : 'danger'" style="margin-left:10px">
          平均变化 {{ intStat.avg_delta > 0 ? '+' : '' }}{{ intStat.avg_delta }}
        </el-tag>
        <el-button size="small" type="primary" style="float:right" @click="openInt">记录一次干预</el-button>
      </template>
      <el-table :data="ints" size="small" empty-text="还没有干预记录">
        <el-table-column label="时间" width="170">
          <template #default="{ row }">{{ fmt(row.created_at) }}</template>
        </el-table-column>
        <el-table-column prop="action" label="措施" width="110" />
        <el-table-column prop="note" label="备注" min-width="180" show-overflow-tooltip />
        <el-table-column label="干预前" width="90">
          <template #default="{ row }">{{ row.prob_before === null ? '-' : (row.prob_before * 100).toFixed(1) + '%' }}</template>
        </el-table-column>
        <el-table-column label="干预后" width="90">
          <template #default="{ row }">{{ row.prob_after === null ? '待下一轮预测' : (row.prob_after * 100).toFixed(1) + '%' }}</template>
        </el-table-column>
        <el-table-column label="变化" width="100">
          <template #default="{ row }">
            <el-tag v-if="row.delta !== null" size="small" :type="row.delta < 0 ? 'success' : 'danger'">
              {{ row.delta > 0 ? '+' : '' }}{{ row.delta.toFixed(3) }}
            </el-tag>
            <span v-else class="tip">—</span>
          </template>
        </el-table-column>
        <el-table-column prop="operator" label="记录人" width="100" />
      </el-table>
      <div class="tip">
        干预后风险取「记录之后的第一条预测」，用自增 id 定位（批量写库同秒会撞车，不能比时间戳）。
        只有观测对比、没有对照组，所以不能说是干预「导致」了风险下降。
      </div>
    </el-card>

    <el-dialog v-model="intDlg" title="记录一次干预" width="460px">
      <el-form label-width="80px">
        <el-form-item label="干预措施">
          <el-select v-model="intForm.action" style="width:100%">
            <el-option v-for="a in ACTIONS" :key="a" :label="a" :value="a" />
          </el-select>
        </el-form-item>
        <el-form-item label="备注">
          <el-input v-model="intForm.note" type="textarea" :rows="3" placeholder="例如：已电话联系，约定每周一次答疑" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="intDlg=false">取消</el-button>
        <el-button type="primary" :loading="intSaving" @click="saveInt">保存</el-button>
      </template>
    </el-dialog>

    <el-card v-if="hist.length" shadow="never" style="margin-top:16px">
      <template #header>
        <span>风险趋势（该生历史预测）</span>
        <el-tag v-if="delta !== null" :type="delta > 0 ? 'danger' : 'success'" size="small" style="margin-left:10px">
          较首次 {{ delta > 0 ? '+' : '' }}{{ delta.toFixed(3) }}
        </el-tag>
        <span class="tip" style="margin-left:10px">共 {{ hist.length }} 次评估</span>
      </template>
      <Chart :option="optHist" height="260px" />
    </el-card>
  </div>
</template>

<script setup>
import { computed, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import api from '../api'
import Chart from '../components/Chart.vue'

const sid = ref(null); const model = ref('xgboost'); const options = ref([]); const searching = ref(false)
const loading = ref(false); const result = ref(null); const wk = ref(null)
const factors = ref([])
const ai = ref(null); const aiLoading = ref(false)
const hist = ref([]); const delta = ref(null)
const opt1 = ref({}); const opt2 = ref({}); const optHist = ref({})

const ACTIONS = ['电话联系', '学习计划', '辅导答疑', '家长沟通', '其他']
const ints = ref([]); const intStat = ref({ avg_delta: null })
const intDlg = ref(false); const intSaving = ref(false)
const intForm = reactive({ action: '电话联系', note: '' })

const maxAbs = computed(() => Math.max(1e-6, ...factors.value.map(f => Math.abs(f.contribution))))
const pct = (f) => Math.round(100 * Math.abs(f.contribution) / maxAbs.value)

const tagType = (lv) => ({ 高: 'danger', 中: 'warning', 低: 'success' }[lv] || 'info')
const ringColor = computed(() => { const p = result.value?.prob || 0; return p >= 0.7 ? '#f56c6c' : p >= 0.5 ? '#e6a23c' : '#67c23a' })
// 与预警名单一致：≥99.5% 不再显示 100%，避免暗示「必然发生」
const pctText = () => { const p = result.value?.prob || 0; return p >= 0.995 ? '≥99.5%' : (p * 100).toFixed(1) + '%' }
const fmt = (t) => (t ? new Date(t).toLocaleString('zh-CN') : '')

async function search(text) {
  if (!text) return
  searching.value = true
  try { options.value = (await api.get('/api/students', { params: { query: text, size: 20 } })).data.items }
  finally { searching.value = false }
}

async function loadHistory(id) {
  try {
    const { data } = await api.get(`/api/predict/history/${id}`, { params: { limit: 50 } })
    hist.value = data.points || []
    delta.value = data.delta
    optHist.value = {
      tooltip: { trigger: 'axis' },
      grid: { left: 50, right: 20, top: 20, bottom: 40 },
      xAxis: { type: 'category', boundaryGap: false,
               data: hist.value.map(p => fmt(p.created_at).slice(5)) },
      yAxis: { type: 'value', min: 0, max: 1, name: '风险概率' },
      series: [{
        type: 'line', smooth: true, symbolSize: 6,
        data: hist.value.map(p => p.prob),
        itemStyle: { color: '#4a90c2' }, areaStyle: { opacity: 0.12 },
        markLine: { silent: true, symbol: 'none', lineStyle: { type: 'dashed', color: '#e6a23c' },
                    data: [{ yAxis: 0.5, label: { formatter: '预警阈值 0.5' } }] }
      }]
    }
  } catch { hist.value = []; delta.value = null }
}

async function loadInterventions(id) {
  try {
    const { data } = await api.get(`/api/predict/interventions/${id}`)
    ints.value = data.items || []
    intStat.value = data
  } catch { ints.value = []; intStat.value = { avg_delta: null } }
}

function openInt() { intForm.action = '电话联系'; intForm.note = ''; intDlg.value = true }
async function saveInt() {
  intSaving.value = true
  try {
    await api.post(`/api/predict/interventions/${sid.value}`,
      { action: intForm.action, note: intForm.note })
    ElMessage.success('已记录干预，下一轮预测后可看到风险变化')
    intDlg.value = false
    await Promise.all([loadInterventions(sid.value), loadHistory(sid.value)])
  } finally { intSaving.value = false }
}

async function onPick(id) {
  result.value = null; factors.value = []; ai.value = null   // 切换学生时清掉上一位的预测与解释
  ints.value = []; intStat.value = { avg_delta: null }
  const { data } = await api.get(`/api/students/${id}/weekly`)
  wk.value = data
  const weeks = data.weeks.map(w => 'W' + w)
  opt1.value = {
    tooltip: { trigger: 'axis' }, grid: { left: 50, right: 20, top: 20, bottom: 30 },
    xAxis: { type: 'category', data: weeks }, yAxis: { type: 'value' },
    series: [{ type: 'line', smooth: true, areaStyle: {}, data: data.clicks_total, itemStyle: { color: '#4a90c2' } }]
  }
  opt2.value = {
    tooltip: { trigger: 'axis' }, legend: { bottom: 0 },
    grid: { left: 50, right: 50, top: 20, bottom: 50 },
    xAxis: { type: 'category', data: weeks },
    yAxis: [{ type: 'value', name: '数量' }, { type: 'value', name: '分数', max: 100 }],
    series: [
      { name: '累计提交', type: 'bar', data: data.n_submitted_cum, itemStyle: { color: '#67c23a' } },
      { name: '累计缺交', type: 'bar', data: data.n_missing_cum, itemStyle: { color: '#f56c6c' } },
      { name: '平均分', type: 'line', yAxisIndex: 1, smooth: true, data: data.avg_score_cum, itemStyle: { color: '#e6a23c' } }
    ]
  }
  loadHistory(id)
  loadInterventions(id)
}

async function predict() {
  loading.value = true
  try {
    result.value = (await api.post('/api/predict/single', { student_id: sid.value, model: model.value })).data
    const ex = (await api.get(`/api/predict/explain/${sid.value}?top_k=8`)).data
    factors.value = ex.factors || []
    await loadHistory(sid.value)
    await loadInterventions(sid.value)
    ElMessage.success('预测完成')
    // LLM 解读较慢，异步加载不阻塞预测结果展示
    ai.value = null; aiLoading.value = true
    api.get(`/api/predict/interpret/${sid.value}`)
      .then(r => { ai.value = r.data })
      .catch(() => {})
      .finally(() => { aiLoading.value = false })
  } finally { loading.value = false }
}
</script>

<style scoped>
.bar { display:flex; gap:10px; align-items:center; }
.rescard { text-align:center; }
.who { font-size:16px; font-weight:600; color:#1f4e79; margin-bottom:8px; }
.lvl { margin-top:8px; }
.meta { color:#888; font-size:12px; margin-top:6px; }
.factor { display:flex; align-items:center; gap:12px; margin:6px 0; }
.flabel { width:210px; font-size:13px; color:#333; text-align:right; }
.pos { color:#f56c6c; font-weight:600; width:70px; text-align:right; }
.neg { color:#67c23a; font-weight:600; width:70px; text-align:right; }
.tip { color:#909399; font-size:12px; margin-top:10px; line-height:1.6; }
.ai-sum { font-size:14px; line-height:1.8; color:#303133; margin:0 0 12px; }
.ai-h { font-size:13px; font-weight:600; color:#1f4e79; margin-bottom:6px; }
.ai-list { margin:0; padding-left:18px; font-size:13px; line-height:1.9; color:#333; }
</style>
