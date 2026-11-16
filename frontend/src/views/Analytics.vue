<template>
  <div>
    <el-row :gutter="16">
      <el-col :span="12"><el-card shadow="never" header="① 测试集模型对比（F1 / ROC-AUC）"><Chart :option="modelOpt" /></el-card></el-col>
      <el-col :span="12"><el-card shadow="never" header="② 预警窗口敏感性（F1%）— 越早预警越难"><Chart :option="windowOpt" /></el-card></el-col>
    </el-row>
    <el-row :gutter="16" style="margin-top:16px">
      <el-col :span="12"><el-card shadow="never" header="③ 小样本对照（F1%，多随机种子均值）"><Chart :option="smallOpt" /></el-card></el-col>
      <el-col :span="12"><el-card shadow="never" header="④ 各课程模块的召回率与 F1"><Chart :option="moduleOpt" /></el-card></el-col>
    </el-row>

    <el-row :gutter="16" style="margin-top:16px">
      <el-col :span="12">
        <el-card shadow="never" header="验证集指标（选模型的口径）">
          <el-table :data="valMetrics" size="small" stripe>
            <el-table-column prop="model" label="模型" width="150" />
            <el-table-column prop="f1" label="F1" :formatter="f4" />
            <el-table-column prop="roc_auc" label="ROC-AUC" :formatter="f4" />
            <el-table-column prop="recall" label="召回率" :formatter="f4" />
          </el-table>
          <div class="tip">选模型在<b>验证集</b>上按 F1 进行，测试集只用于最终报告，避免测试集泄漏。</div>
        </el-card>
      </el-col>
      <el-col :span="12">
        <el-card shadow="never" header="测试集指标明细">
          <el-table :data="metrics" size="small" stripe>
            <el-table-column prop="model" label="模型" width="150" />
            <el-table-column prop="accuracy" label="准确率" :formatter="f4" />
            <el-table-column prop="precision" label="精确率" :formatter="f4" />
            <el-table-column prop="recall" label="召回率" :formatter="f4" />
            <el-table-column prop="f1" label="F1" :formatter="f4" />
            <el-table-column prop="roc_auc" label="ROC-AUC" :formatter="f4" />
            <el-table-column prop="pr_auc" label="PR-AUC" :formatter="f4" />
          </el-table>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16" style="margin-top:16px">
      <el-col :span="14">
        <el-card shadow="never" header="⑤ 概率校准 · 可靠性曲线（对角线=完美校准）">
          <Chart :option="calOpt" height="360px" />
        </el-card>
      </el-col>
      <el-col :span="10">
        <el-card shadow="never" header="校准指标（越小越可信）">
          <el-table :data="calMetrics" size="small" stripe>
            <el-table-column prop="model" label="模型" width="150" />
            <el-table-column prop="brier" label="Brier" :formatter="f4" />
            <el-table-column prop="log_loss" label="LogLoss" :formatter="f4" />
            <el-table-column prop="ece" label="ECE" :formatter="f4" />
          </el-table>
          <div class="tip">ECE 越小表示概率越可信（预测 0.8 的学生里真的约八成学业困难）；<br>
            在线预测的模型同样做了 Platt scaling 概率校准（在验证集上拟合，不碰测试集）。</div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import api from '../api'
import Chart from '../components/Chart.vue'

const metrics = ref([])
const valMetrics = ref([])
const calMetrics = ref([])
const modelOpt = ref({}); const windowOpt = ref({}); const smallOpt = ref({}); const moduleOpt = ref({})
const calOpt = ref({})
const f4 = (row, col, v) => (typeof v === 'number' ? v.toFixed(4) : v)

onMounted(async () => {
  metrics.value = (await api.get('/api/analytics/model-metrics')).data
  valMetrics.value = (await api.get('/api/analytics/val-metrics')).data
  calMetrics.value = (await api.get('/api/analytics/calibration')).data
  const cc = (await api.get('/api/analytics/calibration-curve')).data
  const ws = (await api.get('/api/analytics/window-sweep')).data
  const ss = (await api.get('/api/analytics/small-sample')).data
  const em = (await api.get('/api/analytics/error-by-module')).data

  modelOpt.value = {
    tooltip: { trigger: 'axis' }, legend: { bottom: 0 }, grid: { left: 50, right: 20, top: 30, bottom: 50 },
    // interval:0 + 旋转，避免 ECharts 自动隐藏一半的模型名（默认只显示 2/4 个）
    xAxis: { type: 'category', data: metrics.value.map(m => m.model),
             axisLabel: { interval: 0, rotate: 15 } },
    yAxis: { type: 'value', max: 1 },
    series: [
      { name: 'F1', type: 'bar', data: metrics.value.map(m => m.f1), itemStyle: { color: '#4a90c2' } },
      { name: 'ROC-AUC', type: 'bar', data: metrics.value.map(m => m.roc_auc), itemStyle: { color: '#67c23a' } }
    ]
  }

  const models = ['LSTM', 'LogisticRegression', 'RandomForest', 'XGBoost'].filter(m => ws.some(x => x.model === m))
  const weeks = [...new Set(ws.map(x => x.window_weeks))].sort((a, b) => a - b)
  windowOpt.value = {
    tooltip: { trigger: 'axis' }, legend: { bottom: 0 }, grid: { left: 50, right: 20, top: 30, bottom: 50 },
    xAxis: { type: 'category', data: weeks.map(w => w + '周'), name: '窗口' },
    yAxis: { type: 'value', name: 'F1%' },
    series: models.map(m => ({
      name: m, type: 'line', smooth: true,
      data: weeks.map(w => { const r = ws.find(x => x.window_weeks === w && x.model === m); return r ? +(r.f1 * 100).toFixed(2) : null })
    }))
  }

  const cols = ['LSTM', 'LogisticRegression', 'RandomForest', 'XGBoost'].filter(c => c in (ss[0] || {}))
  smallOpt.value = {
    tooltip: { trigger: 'axis' }, legend: { bottom: 0 }, grid: { left: 50, right: 20, top: 30, bottom: 50 },
    xAxis: { type: 'category', data: ss.map(r => (r.fraction * 100) + '%'), name: '训练数据比例' },
    yAxis: { type: 'value', name: 'F1%', min: 85 },
    // F1 原始值是 0.919 这种小数，y 轴刻度是百分比（min 85），必须 ×100 否则曲线会被压在图底
    series: cols.map(c => ({ name: c, type: 'line', smooth: true, data: ss.map(r => +(100 * +r[c]).toFixed(2)) }))
  }

  moduleOpt.value = {
    tooltip: { trigger: 'axis' }, legend: { bottom: 0 }, grid: { left: 50, right: 20, top: 30, bottom: 50 },
    xAxis: { type: 'category', data: em.map(r => r.code_module) }, yAxis: { type: 'value', max: 1 },
    series: [
      { name: '召回率', type: 'bar', data: em.map(r => r.recall), itemStyle: { color: '#e6a23c' } },
      { name: 'F1', type: 'bar', data: em.map(r => r.f1), itemStyle: { color: '#4a90c2' } }
    ]
  }

  const calModels = [...new Set(cc.map(r => r.model))]
  calOpt.value = {
    tooltip: { trigger: 'axis' },
    legend: { bottom: 0 },
    grid: { left: 55, right: 25, top: 25, bottom: 50 },
    xAxis: { type: 'value', name: '预测概率', min: 0, max: 1 },
    yAxis: { type: 'value', name: '实际正类比例', min: 0, max: 1 },
    series: [
      { name: '完美校准', type: 'line', data: [[0, 0], [1, 1]], symbol: 'none',
        lineStyle: { type: 'dashed', color: '#999' } },
      ...calModels.map(m => ({
        name: m, type: 'line', symbolSize: 7, connectNulls: true,
        data: cc.filter(r => r.model === m).map(r => [r.conf, r.acc])
      }))
    ]
  }
})
</script>

<style scoped>
.tip { color:#909399; font-size:12px; margin-top:8px; line-height:1.6; }
</style>
