<template>
  <div>
    <el-card shadow="never">
      <div class="bar">
        <el-input v-model="q" placeholder="搜索学号 / 姓名" style="width:220px" clearable @keyup.enter="load(1)" />
        <el-select v-model="mod" placeholder="全部课程" style="width:160px" clearable @change="load(1)">
          <el-option v-for="m in modules" :key="m.code_module" :label="`${m.code_module}（${m.count}）`" :value="m.code_module" />
        </el-select>
        <el-button type="primary" @click="load(1)">查询</el-button>
        <span style="flex:1" />
        <el-button type="success" @click="openCreate">新增学生</el-button>
      </div>

      <el-table :data="rows" v-loading="loading" size="small" style="margin-top:12px" stripe>
        <el-table-column type="index" label="#" width="50" />
        <el-table-column prop="student_code" label="学号" width="130" />
        <el-table-column prop="name" label="姓名" width="100" />
        <el-table-column prop="gender" label="性别" width="70" />
        <el-table-column prop="region" label="地区" min-width="140" show-overflow-tooltip />
        <el-table-column prop="code_module" label="课程" width="90" />
        <el-table-column prop="code_presentation" label="学期" width="90" />
        <el-table-column prop="studied_credits" label="学分" width="80" />
        <el-table-column prop="final_result" label="真实结果" width="110">
          <template #default="{ row }"><el-tag size="small" :type="frType(row.final_result)">{{ row.final_result }}</el-tag></template>
        </el-table-column>
        <el-table-column label="操作" width="230" fixed="right">
          <template #default="{ row }">
            <el-button size="small" @click="openDetail(row)">行为</el-button>
            <el-button size="small" type="primary" @click="openEdit(row)">编辑</el-button>
            <el-popconfirm v-if="auth.user?.role === 'admin'" title="确认删除该学生？" @confirm="remove(row.id)">
              <template #reference><el-button size="small" type="danger">删除</el-button></template>
            </el-popconfirm>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination style="margin-top:12px;justify-content:flex-end" layout="total, prev, pager, next"
                     :total="total" :page-size="size" :current-page="page" @current-change="load" />
    </el-card>

    <!-- 新增 / 编辑 -->
    <el-dialog v-model="dlg" :title="form.id ? '编辑学生' : '新增学生'" width="640px">
      <el-form :model="form" label-width="110px">
        <el-row :gutter="12">
          <el-col :span="12"><el-form-item label="学号"><el-input v-model="form.student_code" :disabled="!!form.id" /></el-form-item></el-col>
          <el-col :span="12"><el-form-item label="姓名"><el-input v-model="form.name" /></el-form-item></el-col>
          <el-col :span="12"><el-form-item label="性别">
            <el-select v-model="form.gender"><el-option label="男" value="男" /><el-option label="女" value="女" /></el-select>
          </el-form-item></el-col>
          <el-col :span="12"><el-form-item label="年龄段">
            <el-select v-model="form.age_band"><el-option v-for="v in cat('age_band')" :key="v" :label="v" :value="v" /></el-select>
          </el-form-item></el-col>
          <el-col :span="12"><el-form-item label="地区">
            <el-select v-model="form.region" filterable><el-option v-for="v in cat('region')" :key="v" :label="v" :value="v" /></el-select>
          </el-form-item></el-col>
          <el-col :span="12"><el-form-item label="最高学历">
            <el-select v-model="form.highest_education"><el-option v-for="v in cat('highest_education')" :key="v" :label="v" :value="v" /></el-select>
          </el-form-item></el-col>
          <el-col :span="12"><el-form-item label="IMD">
            <el-select v-model="form.imd_band"><el-option v-for="v in cat('imd_band')" :key="v" :label="v" :value="v" /></el-select>
          </el-form-item></el-col>
          <el-col :span="12"><el-form-item label="残障">
            <el-select v-model="form.disability"><el-option label="否" value="否" /><el-option label="是" value="是" /></el-select>
          </el-form-item></el-col>
          <el-col :span="12"><el-form-item label="既往尝试"><el-input-number v-model="form.num_of_prev_attempts" :min="0" /></el-form-item></el-col>
          <el-col :span="12"><el-form-item label="修读学分"><el-input-number v-model="form.studied_credits" :min="0" /></el-form-item></el-col>
          <el-col :span="12"><el-form-item label="注册时间(天)"><el-input-number v-model="form.date_registration" /></el-form-item></el-col>
          <el-col :span="12"><el-form-item label="课程模块"><el-input v-model="form.code_module" /></el-form-item></el-col>
          <el-col :span="12"><el-form-item label="学期"><el-input v-model="form.code_presentation" /></el-form-item></el-col>
          <el-col :span="12"><el-form-item label="真实结果">
            <el-select v-model="form.final_result"><el-option v-for="v in ['Pass','Distinction','Fail','Withdrawn']" :key="v" :label="v" :value="v" /></el-select>
          </el-form-item></el-col>
        </el-row>
      </el-form>
      <template #footer><el-button @click="dlg=false">取消</el-button><el-button type="primary" @click="save">保存</el-button></template>
    </el-dialog>

    <!-- 周行为 -->
    <el-drawer v-model="drawer" :title="`${cur.name}（${cur.student_code}）近 20 周学习行为`" size="60%">
      <Chart v-if="wk" :option="opt1" />
      <Chart v-if="wk" :option="opt2" height="300px" />
    </el-drawer>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import api from '../api'
import { auth } from '../store'
import Chart from '../components/Chart.vue'

const rows = ref([]); const total = ref(0); const page = ref(1); const size = 20
const q = ref(''); const mod = ref(''); const modules = ref([]); const loading = ref(false)
const dlg = ref(false); const form = reactive({})
const drawer = ref(false); const cur = ref({}); const wk = ref(null)
const catValues = ref({})

const frType = (v) => ({ Pass: 'success', Distinction: 'success', Fail: 'danger', Withdrawn: 'warning' }[v] || 'info')
const cat = (k) => catValues.value[k] || []

async function load(p = 1) {
  page.value = p; loading.value = true
  try {
    const { data } = await api.get('/api/students', { params: { query: q.value, code_module: mod.value, page: p, size } })
    rows.value = data.items; total.value = data.total
  } finally { loading.value = false }
}

function openCreate() { Object.keys(form).forEach(k => delete form[k]); dlg.value = true }
function openEdit(row) { Object.assign(form, row); dlg.value = true }

async function save() {
  if (!form.student_code) return ElMessage.warning('请填写学号')
  if (form.id) await api.put(`/api/students/${form.id}`, form)
  else await api.post('/api/students', form)
  ElMessage.success('已保存'); dlg.value = false; load(page.value)
}
async function remove(id) { await api.delete(`/api/students/${id}`); ElMessage.success('已删除'); load(page.value) }

async function openDetail(row) {
  cur.value = row; wk.value = null; drawer.value = true
  const { data } = await api.get(`/api/students/${row.id}/weekly`)
  wk.value = data
  buildOpts(data)
}

const opt1 = ref({})
const opt2 = ref({})
function buildOpts(d) {
  const weeks = d.weeks.map(w => 'W' + w)
  opt1.value = {
    title: { text: '每周点击量', left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { trigger: 'axis' }, grid: { left: 50, right: 20, top: 40, bottom: 30 },
    xAxis: { type: 'category', data: weeks }, yAxis: { type: 'value' },
    series: [{ type: 'line', smooth: true, areaStyle: {}, data: d.clicks_total, itemStyle: { color: '#4a90c2' } }]
  }
  opt2.value = {
    title: { text: '累计提交 / 缺交 与 平均分', left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { trigger: 'axis' }, legend: { bottom: 0 },
    grid: { left: 50, right: 50, top: 40, bottom: 50 },
    xAxis: { type: 'category', data: weeks },
    yAxis: [{ type: 'value', name: '数量' }, { type: 'value', name: '分数', max: 100 }],
    series: [
      { name: '累计提交', type: 'bar', data: d.n_submitted_cum, itemStyle: { color: '#67c23a' } },
      { name: '累计缺交', type: 'bar', data: d.n_missing_cum, itemStyle: { color: '#f56c6c' } },
      { name: '平均分', type: 'line', yAxisIndex: 1, smooth: true, data: d.avg_score_cum, itemStyle: { color: '#e6a23c' } }
    ]
  }
}

onMounted(async () => {
  await load(1)
  modules.value = (await api.get('/api/students/modules')).data
  catValues.value = (await api.get('/api/analytics/bundle-info')).data.cat_values || {}
})
</script>

<style scoped>.bar { display:flex; align-items:center; gap:10px; }</style>
