<template>
  <div>
    <el-row :gutter="16">
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num">{{ s.students }}</div><div class="lbl">学生总数</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num danger">{{ s.risk_distribution?.高 || 0 }}</div><div class="lbl">高风险</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num warn">{{ s.risk_distribution?.中 || 0 }}</div><div class="lbl">中风险</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num ok">{{ s.risk_distribution?.低 || 0 }}</div><div class="lbl">低风险</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num">{{ s.modules }}</div><div class="lbl">课程模块</div></div></el-card></el-col>
      <el-col :span="4"><el-card shadow="hover"><div class="stat"><div class="num">{{ s.predictions }}</div><div class="lbl">预测次数</div></div></el-card></el-col>
    </el-row>

    <el-row :gutter="16" style="margin-top:16px">
      <el-col :span="12"><el-card shadow="never" header="学生最终结果分布"><Chart :option="resultOpt" /></el-card></el-col>
      <el-col :span="12"><el-card shadow="never" header="风险等级分布"><Chart :option="riskOpt" /></el-card></el-col>
    </el-row>

    <el-card v-if="isStaff()" shadow="never" header="高风险预警（Top 8）" style="margin-top:16px">
      <el-table :data="alerts" size="small" v-loading="loading">
        <el-table-column prop="student_code" label="学号" width="130" />
        <el-table-column prop="name" label="姓名" width="100" />
        <el-table-column prop="code_module" label="课程" width="90" />
        <el-table-column label="风险概率" width="220">
          <template #default="{ row }">
            <el-progress :percentage="Math.round(row.prob * 100)" :color="progColor(row.prob)"
                         :format="() => (row.prob >= 0.995 ? '≥99.5%' : (row.prob * 100).toFixed(1) + '%')" />
          </template>
        </el-table-column>
        <el-table-column prop="risk_level" label="等级" width="80">
          <template #default="{ row }"><el-tag :type="tagType(row.risk_level)">{{ row.risk_level }}</el-tag></template>
        </el-table-column>
        <el-table-column prop="final_result" label="真实结果" width="110" />
      </el-table>
    </el-card>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import api from '../api'
import { isStaff } from '../store'
import Chart from '../components/Chart.vue'

const s = ref({})
const alerts = ref([])
const loading = ref(false)
const tagType = (lv) => ({ 高: 'danger', 中: 'warning', 低: 'success' }[lv] || 'info')
const progColor = (p) => (p >= 0.7 ? '#f56c6c' : p >= 0.5 ? '#e6a23c' : '#67c23a')

const resultOpt = computed(() => ({
  tooltip: { trigger: 'axis' },
  grid: { left: 40, right: 20, top: 30, bottom: 30 },
  xAxis: { type: 'category', data: Object.keys(s.value.result_distribution || {}) },
  yAxis: { type: 'value' },
  series: [{ type: 'bar', data: Object.values(s.value.result_distribution || {}), itemStyle: { color: '#4a90c2' }, barWidth: '45%' }]
}))

const riskOpt = computed(() => ({
  tooltip: { trigger: 'item' },
  legend: { bottom: 0 },
  series: [{
    type: 'pie', radius: ['40%', '65%'],
    data: [
      { name: '高风险', value: s.value.risk_distribution?.高 || 0, itemStyle: { color: '#f56c6c' } },
      { name: '中风险', value: s.value.risk_distribution?.中 || 0, itemStyle: { color: '#e6a23c' } },
      { name: '低风险', value: s.value.risk_distribution?.低 || 0, itemStyle: { color: '#67c23a' } }
    ]
  }]
}))

onMounted(async () => {
  s.value = (await api.get('/api/analytics/summary')).data
  if (isStaff()) {
    loading.value = true
    try {
      const { data } = await api.get('/api/predict/alerts', { params: { threshold: 0.6, size: 8 } })
      alerts.value = data.items || []
    } finally { loading.value = false }
  }
})
</script>

<style scoped>
.stat { text-align:center; padding:6px 0; }
.num { font-size:26px; font-weight:700; color:#1f4e79; }
.num.danger { color:#f56c6c; } .num.warn { color:#e6a23c; } .num.ok { color:#67c23a; }
.lbl { color:#888; font-size:13px; margin-top:4px; }
</style>
