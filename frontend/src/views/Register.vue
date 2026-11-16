<template>
  <div class="register-wrap">
    <el-card class="register-card">
      <h2 style="margin:0 0 6px">注册账号</h2>
      <p class="sub">学生学业成绩预测与预警系统</p>
      <el-form :model="form" label-width="80px">
        <el-form-item label="用户名">
          <el-input v-model="form.username" placeholder="3-32 位，登录用" />
        </el-form-item>
        <el-form-item label="姓名">
          <el-input v-model="form.name" placeholder="真实姓名 / 昵称" />
        </el-form-item>
        <el-form-item label="角色">
          <el-radio-group v-model="form.role">
            <el-radio-button value="teacher">教师</el-radio-button>
            <el-radio-button value="student">学生</el-radio-button>
          </el-radio-group>
          <div class="hint">管理员账号需由现有管理员在「用户管理」中创建</div>
        </el-form-item>
        <el-form-item label="密码">
          <el-input v-model="form.password" type="password" show-password placeholder="至少 6 位" />
        </el-form-item>
        <el-form-item label="确认密码">
          <el-input v-model="form.password2" type="password" show-password placeholder="再次输入密码" />
        </el-form-item>
        <el-button type="primary" size="large" style="width:100%" :loading="loading" @click="submit">注 册</el-button>
      </el-form>
      <div style="text-align:right;margin-top:10px">
        <el-link type="primary" @click="$router.push('/login')">已有账号？返回登录</el-link>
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
const form = reactive({ username: '', name: '', role: 'teacher', password: '', password2: '' })

async function submit() {
  if (!form.username || form.username.length < 3) return ElMessage.warning('用户名至少 3 位')
  if (!form.password || form.password.length < 6) return ElMessage.warning('密码至少 6 位')
  if (form.password !== form.password2) return ElMessage.warning('两次输入的密码不一致')
  loading.value = true
  try {
    const { data } = await api.post('/api/auth/register', {
      username: form.username, password: form.password, name: form.name, role: form.role
    })
    setAuth(data.access_token, data.user)
    ElMessage.success('注册成功，已自动登录')
    router.push('/dashboard')
  } finally { loading.value = false }
}
</script>

<style scoped>
.register-wrap { height: 100vh; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #1f4e79 0%, #2e5c8a 50%, #4a90c2 100%); }
.register-card { width: 440px; padding: 12px 8px; border-radius: 12px; }
.register-card h2 { font-size: 20px; color: #1f4e79; }
.sub { color: #888; font-size: 13px; margin: 0 0 18px; }
.hint { color: #a0a0a0; font-size: 12px; line-height: 1.6; }
</style>
