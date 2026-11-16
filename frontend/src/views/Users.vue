<template>
  <div>
    <el-card shadow="never">
      <div class="bar">
        <el-input v-model="q" placeholder="搜索用户名 / 姓名" style="width:240px" clearable @input="filtered" />
        <el-select v-model="roleFilter" placeholder="全部角色" style="width:150px" clearable @change="filtered">
          <el-option label="管理员" value="admin" />
          <el-option label="教师" value="teacher" />
          <el-option label="学生" value="student" />
        </el-select>
        <span style="flex:1" />
        <el-button type="success" @click="openCreate">新增用户</el-button>
      </div>

      <el-table :data="view" v-loading="loading" size="small" style="margin-top:12px" stripe>
        <el-table-column type="index" label="#" width="55" />
        <el-table-column prop="id" label="ID" width="60" />
        <el-table-column prop="username" label="用户名" width="150" />
        <el-table-column prop="name" label="姓名" width="130" />
        <el-table-column label="角色" width="110">
          <template #default="{ row }">
            <el-tag :type="roleType(row.role)">{{ roleText(row.role) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="student_id" label="关联学生ID" width="110">
          <template #default="{ row }">{{ row.student_id ?? '—' }}</template>
        </el-table-column>
        <el-table-column label="操作" min-width="260" fixed="right">
          <template #default="{ row }">
            <el-button size="small" type="primary" @click="openEdit(row)">编辑</el-button>
            <el-button size="small" @click="openReset(row)">重置密码</el-button>
            <el-popconfirm title="确认删除该用户？" :disabled="row.id === me?.id" @confirm="remove(row)">
              <template #reference>
                <el-button size="small" type="danger" :disabled="row.id === me?.id">
                  {{ row.id === me?.id ? '当前账号' : '删除' }}
                </el-button>
              </template>
            </el-popconfirm>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <!-- 新增 / 编辑 -->
    <el-dialog v-model="dlg" :title="form.id ? '编辑用户' : '新增用户'" width="480px">
      <el-form :model="form" label-width="90px">
        <el-form-item label="用户名">
          <el-input v-model="form.username" :disabled="!!form.id" />
        </el-form-item>
        <el-form-item label="姓名"><el-input v-model="form.name" /></el-form-item>
        <el-form-item label="角色">
          <el-select v-model="form.role">
            <el-option label="管理员" value="admin" />
            <el-option label="教师" value="teacher" />
            <el-option label="学生" value="student" />
          </el-select>
        </el-form-item>
        <el-form-item label="关联学生ID" v-if="form.role === 'student'">
          <el-input-number v-model="form.student_id" :min="1" />
          <span class="hint">用于「学生」角色查看本人风险</span>
        </el-form-item>
        <el-form-item label="密码" v-if="!form.id">
          <el-input v-model="form.password" type="password" show-password placeholder="至少 6 位" />
        </el-form-item>
      </el-form>
      <template #footer><el-button @click="dlg=false">取消</el-button><el-button type="primary" @click="save">保存</el-button></template>
    </el-dialog>

    <!-- 重置密码 -->
    <el-dialog v-model="rstDlg" title="重置密码" width="420px">
      <p>为用户 <b>{{ cur.username }}</b> 设置新密码：</p>
      <el-input v-model="newPwd" type="password" show-password placeholder="至少 6 位" />
      <template #footer><el-button @click="rstDlg=false">取消</el-button><el-button type="primary" @click="doReset">确定</el-button></template>
    </el-dialog>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import api from '../api'
import { auth } from '../store'

const me = auth.user
const users = ref([]); const view = ref([]); const loading = ref(false)
const q = ref(''); const roleFilter = ref('')
const dlg = ref(false); const form = reactive({})
const rstDlg = ref(false); const cur = ref({}); const newPwd = ref('')

const roleText = (r) => ({ admin: '管理员', teacher: '教师', student: '学生' }[r] || r)
const roleType = (r) => ({ admin: 'danger', teacher: 'primary', student: 'success' }[r] || 'info')

function filtered() {
  view.value = users.value.filter(u =>
    (!roleFilter.value || u.role === roleFilter.value) &&
    (!q.value || u.username.includes(q.value) || (u.name || '').includes(q.value)))
}

async function load() {
  loading.value = true
  try { users.value = (await api.get('/api/auth/users')).data; filtered() }
  finally { loading.value = false }
}

function openCreate() { Object.keys(form).forEach(k => delete form[k]); form.role = 'teacher'; dlg.value = true }
function openEdit(row) { Object.assign(form, row); dlg.value = true }

async function save() {
  if (!form.id) {
    if (!form.username) return ElMessage.warning('请填写用户名')
    if (!form.password || form.password.length < 6) return ElMessage.warning('密码至少 6 位')
    await api.post('/api/auth/users', {
      username: form.username, password: form.password, name: form.name,
      role: form.role, student_id: form.role === 'student' ? form.student_id : null
    })
  } else {
    await api.put(`/api/auth/users/${form.id}`, {
      name: form.name, role: form.role,
      student_id: form.role === 'student' ? form.student_id : null
    })
  }
  ElMessage.success('已保存'); dlg.value = false; load()
}

function openReset(row) { cur.value = row; newPwd.value = ''; rstDlg.value = true }
async function doReset() {
  if (!newPwd.value || newPwd.value.length < 6) return ElMessage.warning('密码至少 6 位')
  await api.put(`/api/auth/users/${cur.value.id}`, { password: newPwd.value })
  ElMessage.success('密码已重置'); rstDlg.value = false
}

async function remove(row) { await api.delete(`/api/auth/users/${row.id}`); ElMessage.success('已删除'); load() }

onMounted(load)
</script>

<style scoped>
.bar { display:flex; align-items:center; gap:10px; }
.hint { color:#a0a0a0; font-size:12px; margin-left:8px; }
</style>
