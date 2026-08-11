plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.jetbrains.kotlin.android)
}

android {
    namespace = "com.example.hrpapp.mobile"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.hrpapp"
        minSdk = 30
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    implementation(project(":shared"))
    implementation(libs.play.services.wearable)
    implementation(libs.polar.ble.sdk)
    implementation(libs.rxjava)
    implementation(libs.rxandroid)
    implementation(libs.documentfile)
    implementation(libs.activity.compose)
    implementation(libs.fragment.ktx)
}
