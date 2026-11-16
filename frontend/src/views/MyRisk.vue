<template>
  <el-card shadow="never" v-loading="loading" header="我的学业风险（模型实时评估）">
    <el-result v-if="data" :icon="icon" :title="'风险等级：' + data.risk_level"
               :sub-title="`${data.name}（${data.student_code}）　学业困难概率：${(data.prob * 100).toFixed(1)}%`">
      <template #extra>
        <el-progress :percentage="Math.round(data.prob * 100)" :color="progColor(data.prob)"
                     :format="() => (data.prob * 100).toFixed(1) + '%'" style="max-width:420px" />
        <p style="color:#999;margin-top:12px">提示：该结果基于你课程前 20 周的学习行为（点击 / 活跃 / 作业提交与成绩）自动评估，越高表示越需要及早投入。</p>
      </template>
    </el-result>
  </el-card>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import api from '../api'

const data = ref(null)
const loading = ref(false)
const icon = computed(() => (data.value?.prob >= 0.5 ? 'warning' : 'success'))
const progColor = (p) => (p >= 0.7 ? '#f56c6c' : p >= 0.5 ? '#e6a23c' : '#67c23a')

onMounted(async () => {
  loading.value = true
  try { data.value = (await api.get('/api/predict/me')).data } finally { loading.value = false }
})
</script>
