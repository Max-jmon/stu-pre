<template>
  <div class="login-wrap">
    <el-card class="login-card">
      <h2 style="margin:0 0 6px">学生学业成绩预测与预警系统</h2>
      <p class="sub">OULAD 学习行为 · LSTM / XGBoost 提前预警</p>
      <el-form :model="form" @keyup.enter="submit">
        <el-form-item>
          <el-input v-model="form.username" placeholder="用户名" size="large">
            <template #prefix><el-icon><User /></el-icon></template>
          </el-input>
        </el-form-item>
        <el-form-item>
          <el-input v-model="form.password" type="password" placeholder="密码" size="large" show-password>
            <template #prefix><el-icon><Lock /></el-icon></template>
          </el-input>
        </el-form-item>
        <el-button type="primary" size="large" style="width:100%" :loading="loading" @click="submit">登 录</el-button>
      </el-form>
      <div style="text-align:right;margin-top:8px">
        <el-link type="primary" @click="$router.push('/register')">没有账号？去注册</el-link>
      </div>
      <el-divider>演示账号</el-divider>
      <div class="demo">
        <el-button size="small" @click="fill('admin')">管理员 admin</el-button>
        <el-button size="small" @click="fill('teacher')">教师 teacher</el-button>
        <el-button size="small" @click="fill('student')">学生 student</el-button>
      </div>
    </el-card>
  </div>
</template>

<script setup>
import { reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import api from '../api'
import { setAuth } from '../store'

const router = useRouter()
const loading = ref(false)
const form = reactive({ username: '', password: '' })
const accounts = { admin: 'admin123', teacher: 'teacher123', student: 'student123' }

function fill(u) { form.username = u; form.password = accounts[u] }

async function submit() {
  if (!form.username || !form.password) return ElMessage.warning('请输入用户名和密码')
  loading.value = true
  try {
    const { data } = await api.post('/api/auth/login', form)
    setAuth(data.access_token, data.user)
    ElMessage.success('登录成功，欢迎 ' + data.user.name)
    router.push('/dashboard')
  } finally { loading.value = false }
}
</script>

<style scoped>
.login-wrap { height: 100vh; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #1f4e79 0%, #2e5c8a 50%, #4a90c2 100%); }
.login-card { width: 400px; padding: 12px 8px; border-radius: 12px; }
.login-card h2 { font-size: 20px; color: #1f4e79; }
.sub { color: #888; font-size: 13px; margin: 0 0 20px; }
.demo { display: flex; justify-content: center; gap: 8px; }
</style>
