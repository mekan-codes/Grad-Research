plugins {
    id("com.android.application")
}

android {
    namespace = "com.researchlogger.phone"
    compileSdk = 36
    sourceSets.getByName("main").java.srcDir("../protocol-ui/src/main/java")
    sourceSets.getByName("androidTest").java.srcDir("../protocol-ui/src/androidTest/java")

    defaultConfig {
        applicationId = "com.researchlogger"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "com.researchlogger.validation.ProtocolUiCheck"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    splits {
        abi {
            isEnable = true
            reset()
            include("arm64-v8a", "armeabi-v7a", "x86", "x86_64")
        }
    }
}

dependencies {
    implementation("androidx.core:core:1.9.0")
    implementation("com.google.android.gms:play-services-wearable:19.0.0")
    implementation("com.github.polarofficial:polar-ble-sdk:6.4.0")
    implementation("io.reactivex.rxjava3:rxjava:3.1.8")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.27.0")

    testImplementation("junit:junit:4.13.2")
}
