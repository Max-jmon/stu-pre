import { createRouter, createWebHashHistory } from 'vue-router'
import { auth } from '../store'

const routes = [
  { path: '/login', component: () => import('../views/Login.vue') },
  { path: '/register', component: () => import('../views/Register.vue') },
  {
    path: '/', component: () => import('../views/Layout.vue'), redirect: '/dashboard',
    children: [
      { path: 'dashboard', component: () => import('../views/Dashboard.vue'), meta: { title: '工作台' } },
      { path: 'students', component: () => import('../views/Students.vue'), meta: { title: '学生管理', roles: ['admin', 'teacher'] } },
      { path: 'predict', component: () => import('../views/Predict.vue'), meta: { title: '风险预测', roles: ['admin', 'teacher'] } },
      { path: 'alerts', component: () => import('../views/Alerts.vue'), meta: { title: '预警名单', roles: ['admin', 'teacher'] } },
      { path: 'analytics', component: () => import('../views/Analytics.vue'), meta: { title: '实验看板' } },
      { path: 'users', component: () => import('../views/Users.vue'), meta: { title: '用户管理', roles: ['admin'] } },
      { path: 'my', component: () => import('../views/MyRisk.vue'), meta: { title: '我的学业风险' } },
    ]
  }
]

const router = createRouter({ history: createWebHashHistory(), routes })

router.beforeEach((to) => {
  if (to.path !== '/login' && !auth.token) return '/login'
  const roles = to.meta?.roles
  if (roles && !roles.includes(auth.user?.role)) return '/dashboard'
  return true
})

export default router
