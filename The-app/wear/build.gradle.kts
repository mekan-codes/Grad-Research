plugins {
    id("com.android.application")
}

android {
    namespace = "com.researchlogger.wear"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.researchlogger"
        minSdk = 30
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(fileTree(mapOf("dir" to "libs", "include" to listOf("*.aar"))))
    implementation("com.google.android.gms:play-services-wearable:19.0.0")
}
